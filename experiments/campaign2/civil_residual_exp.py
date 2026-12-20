"""Phase 2 Round 4 — Civil Comments residual-stage candidate v1 + three controls (C4).

Discovery only: train200k (shard-0 stratified seed 42) -> dedup validation (96,538).
**Test is never downloaded or read.**

Pipeline
  base            : C2 frozen strongest classic `B_charword_sgd`
                    (char_wb 3-5 + word 1-2 TF-IDF union <=50k each, 7 per-target
                    SGDClassifier(log_loss, alpha=3e-6, seed 42)).
  base_margin     : logit(base_oof) on train200k (C2' 3-fold OOF artifact if present,
                    else C4 fallback 2-fold OOF of the exact recipe on the 4 primary
                    targets); val uses logit(C2 full-train base val prob).
  semantic block  : C3 `civil_semantic` predicates for the 4 primary tasks
                    (<=60 tree columns; train support <30 routed to RuleLayer).
  residual stage  : C4 `curlie_harness.ResidualStage` (4 OvR XGB with
                    base_margin=logit(base); semantic columns only, no base features).
  controls        : P3(a) ablation = base (no semantic residual) vs candidate;
                    P3(b) lexical control = same column budget lexical word/char-bigram
                    residual features selected by MI with train-OOF residual bins
                    (train only, non-nested; disclosed);
                    P3(c) placebo = row-shuffled semantic block (train/val independently).
  eval            : primary = Δtoxicity PR-AUC (paired bootstrap B=2000, seed 20261220,
                    shared resamples); secondary = 4-task macro PR-AUC, macro-F1@val
                    thresholds; guardrails per annex B §5 (macro-PR-AUC / macro-F1
                    Δ CI lower >= -0.01).

Stages: `--stage fit` caches arrays/JSON under `--cache-dir`; `--stage eval` runs the
paired bootstrap and writes the final result JSON; `all` runs both.

Run:
  uv run python -m experiments.campaign2.civil_residual_exp --stage all
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402
from experiments.campaign2 import curlie_residual_exp as rx  # noqa: E402
from experiments.campaign2.harness import to_jsonable  # noqa: E402

CACHE = ROOT / ".cache" / "campaign2" / "civil_comments"
OUT_DEFAULT = ROOT / "results" / "campaign2" / "civil_residual_v1.json"
STATE_DIR = ROOT / ".cache" / "campaign2" / "civil_residual_v1"
FREEZE_JSON = ROOT / "results" / "campaign2" / "civil_baseline_freeze.json"
BASELINES_JSON = ROOT / "results" / "campaign2" / "civil_baselines.json"

LABELS = [
    "toxicity", "severe_toxicity", "obscene", "threat",
    "insult", "identity_attack", "sexual_explicit",
]
PRIMARY = ["toxicity", "insult", "obscene", "identity_attack"]
PRIMARY_IDX = [LABELS.index(c) for c in PRIMARY]  # [0, 4, 2, 5]
N_TASKS = len(PRIMARY)
BASE_ID = "B_charword_sgd"
FALLBACK_OOF = "train200k_oof_prob_charword_sgd_4primary_2fold.npy"
C2_OOF = "train200k_oof_prob_charword_sgd.npy"

RES_CFG_BASE = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 8,
    "max_semantic_cols": 60,
    "max_interaction_cols": 12,
    "interaction_pairs": [],
    "seed": SEED,
}
MAX_SEM_COLS = 60
UNUSED_RARE_SUPPORT = 30


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# data + base assets
# --------------------------------------------------------------------------
def load_primary_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train200k + dedup validation texts and 4 primary binary labels."""
    ycols = [f"y_{c}" for c in PRIMARY]
    tr = pd.read_parquet(CACHE / "train200k.parquet", columns=["text", *ycols])
    va = pd.read_parquet(CACHE / "validation_dedup.parquet", columns=["text"])
    y_tr = tr[ycols].to_numpy(np.int8)
    y_va = np.load(CACHE / "val_y_primary.npy")  # PRIMARY order
    if y_va.shape != (len(va), N_TASKS) or not np.isin(y_va, (0, 1)).all():
        raise ValueError(f"unexpected val_y_primary shape/values {y_va.shape}")
    if len(tr) != 200000:
        raise ValueError(f"expected train200k=200000 rows, got {len(tr)}")
    return (
        tr["text"].astype(str).to_numpy(),
        va["text"].astype(str).to_numpy(),
        y_tr,
        y_va.astype(np.int8),
    )


def load_base_assets(y_va: np.ndarray) -> dict:
    """Frozen B_charword_sgd thresholds/val probs; verify against C2 numbers."""
    freeze = json.loads(FREEZE_JSON.read_text())
    baselines = json.loads(BASELINES_JSON.read_text())
    bm = baselines["models"][BASE_ID]
    if freeze["strongest_classic_baseline"]["id"] != BASE_ID:
        raise ValueError("freeze strongest baseline is not B_charword_sgd")
    th_all = freeze["strongest_classic_baseline"]["thresholds"]
    if freeze["strongest_classic_baseline"]["labels_order"] != LABELS:
        raise ValueError("unexpected frozen label order")
    th_primary = np.asarray([th_all[PRIMARY_IDX[j]] for j in range(N_TASKS)], dtype=np.float64)
    prob7 = np.load(CACHE / "val_prob_charword_sgd.npy")
    if prob7.shape != (len(y_va), len(LABELS)):
        raise ValueError(f"unexpected val prob shape {prob7.shape}")
    prob = prob7[:, PRIMARY_IDX].astype(np.float64)
    p4 = ev.evaluate_multilabel(y_va, prob, thresholds=th_primary, labels=PRIMARY)
    ptox = ev.evaluate_multilabel(
        y_va[:, [0]], prob[:, [0]], thresholds=[th_primary[0]], labels=["toxicity"])
    checks = {
        "tox_ap": abs(ptox["metrics"]["mAP"] - bm["primary_toxicity_pr_auc"]) < 1e-6,
        "macro_ap": abs(p4["metrics"]["mAP"] - bm["primary_macro_pr_auc"]) < 1e-6,
        "macro_f1": abs(p4["metrics"]["macro_f1"] - bm["primary_macro_f1_tuned"]) < 1e-6,
        "macro_auc": abs(p4["metrics"]["macro_auc"] - bm["primary_macro_roc_auc"]) < 1e-6,
    }
    if not all(checks.values()):
        raise ValueError(f"base replay mismatch vs C2 JSON: {checks}")
    return {
        "id": BASE_ID,
        "thresholds_primary": th_primary,
        "thresholds_hash_primary": ev.threshold_vector_hash(th_primary),
        "frozen_thresholds_all7": [float(x) for x in th_all],
        "val_prob_primary": prob,
        "val_prob7_sha256": _sha256_file(CACHE / "val_prob_charword_sgd.npy"),
        "point4": p4,
        "point_tox": ptox,
        "checks_vs_c2": checks,
        "freeze_schema": freeze["schema"],
    }


def load_train_oof(y_tr: np.ndarray, n_tr: int) -> tuple[np.ndarray, dict]:
    """Return (n_tr, 4) train OOF probabilities in PRIMARY order + provenance."""
    c2_prob = CACHE / C2_OOF
    c2_row = CACHE / "train200k_rowkey.npy"
    c2_y = CACHE / "train200k_y_primary.npy"
    if c2_prob.exists():
        prob7 = np.load(c2_prob)
        rowkey = np.load(c2_row).astype(np.int64)
        if prob7.shape != (n_tr, len(LABELS)):
            raise ValueError(f"unexpected C2 OOF shape {prob7.shape}")
        if sorted(rowkey.tolist()) != list(range(n_tr)):
            raise ValueError("C2 rowkey is not a permutation of 0..n-1")
        if c2_y.exists():
            y2 = np.load(c2_y)
            if y2.shape != (n_tr, N_TASKS) or not np.array_equal(y2, y_tr):
                raise ValueError("C2 train primary labels differ from train200k.parquet")
        prob = np.empty((n_tr, N_TASKS), dtype=np.float64)
        prob[rowkey] = prob7[:, PRIMARY_IDX].astype(np.float64)
        meta = {
            "source": "c2_prime_3fold",
            "path": f".cache/campaign2/civil_comments/{C2_OOF}",
            "sha256": _sha256_file(c2_prob),
            "rowkey_path": f".cache/campaign2/civil_comments/train200k_rowkey.npy",
            "rowkey_sha256": _sha256_file(c2_row),
            "shape": list(prob7.shape),
            "recipe": "C2' 3-fold StratifiedKFold (toxicity, seed 42) OOF of the exact "
                      "B_charword_sgd recipe on train200k; primary prob columns extracted",
            "labels_order": list(LABELS),
            "primary_probability_indices": PRIMARY_IDX,
        }
    else:
        c3_prob = CACHE / "c3_train_oof3f_prob_primary5.npy"
        c3_meta_path = ROOT / "results" / "campaign2" / "civil_semantic_base_oof.json"
        if c3_prob.exists() and c3_meta_path.exists():
            p5 = np.load(c3_prob)
            if p5.shape != (n_tr, 5):
                raise ValueError(f"unexpected C3 fallback OOF shape {p5.shape}")
            prob = p5[:, :N_TASKS].astype(np.float64)  # columns: toxicity, insult, obscene, identity_attack, threat
            meta = {
                "source": "c3_prime_fallback_3fold_primary4of5",
                "path": ".cache/campaign2/civil_comments/c3_train_oof3f_prob_primary5.npy",
                "sha256": _sha256_file(c3_prob),
                "shape": list(p5.shape),
                "recipe": "3-fold StratifiedKFold (toxicity, seed 42) OOF of the exact "
                          "B_charword_sgd recipe on train200k (C3' fallback, folds run in "
                          "parallel); primary 4 columns [0..3] used",
                "note": "C2' official OOF artifact was not on disk when fit ran; C3' fallback "
                        "3-fold OOF (same split/recipe as civil_oof.py) adopted instead.",
                "meta_path": "results/campaign2/civil_semantic_base_oof.json",
            }
        else:
            fb = STATE_DIR / FALLBACK_OOF
            if not fb.exists():
                raise FileNotFoundError(
                    f"no train OOF available: C2' ({c2_prob}), C3' fallback, or "
                    f"own fallback ({fb})")
            prob = np.load(fb).astype(np.float64)
            fb_meta = json.loads((STATE_DIR / "fallback_oof_meta.json").read_text())
            if prob.shape != (n_tr, N_TASKS):
                raise ValueError(f"unexpected fallback OOF shape {prob.shape}")
            y_fb = np.load(STATE_DIR / "train200k_y_primary.npy")
            if not np.array_equal(y_fb, y_tr):
                raise ValueError("fallback OOF labels differ from train200k.parquet")
            meta = {
                "source": "c4_fallback_2fold_primary",
                "path": f".cache/campaign2/civil_residual_v1/{FALLBACK_OOF}",
                "sha256": _sha256_file(fb),
                "shape": list(prob.shape),
                "recipe": fb_meta.get("recipe"),
                "runtime_s": fb_meta.get("runtime_s"),
                "note": "C2' 3-fold OOF artifact was not present when fit ran; fallback is the "
                        "exact B_charword_sgd recipe fit on 100k rows/fold for the 4 primary "
                        "targets only (2-fold StratifiedKFold by toxicity, seed 42).",
            }
    if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise ValueError("invalid OOF probabilities")
    meta["per_task_oof_ap"] = {
        PRIMARY[j]: float(average_precision_score(y_tr[:, j], prob[:, j]))
        for j in range(N_TASKS)
    }
    return prob, meta


# --------------------------------------------------------------------------
# semantic features (C3 civil_semantic adapter)
# --------------------------------------------------------------------------
#: when a predicate targets several primary labels, attribute it to the most
#: specific one (used only for metadata / rare-rule class routing; the semantic
#: block itself keeps all columns raw when <=60).
_TARGET_PRIORITY = ["identity_attack", "obscene", "insult", "toxicity"]


def load_semantic_raw(
    text_tr: np.ndarray, text_va: np.ndarray, *, n_jobs: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Compute C3 `civil_semantic` predicate features on train/val texts.

    Returns (F_tr, F_va, info) where F_* are n x K numeric DataFrames of raw
    predicate values and info carries columns/target-label metadata.
    """
    try:
        cs = importlib.import_module("experiments.campaign2.civil_semantic")
        module_name = "experiments.campaign2.civil_semantic"
    except ModuleNotFoundError:
        cs = importlib.import_module("experiments.campaign2.civil_semantic_fallback")
        module_name = "experiments.campaign2.civil_semantic_fallback"
    fn = getattr(cs, "semantic_features", None)
    if fn is None:
        raise AttributeError("civil_semantic module has no semantic_features()")
    import inspect
    kwargs = {}
    if "n_jobs" in inspect.signature(fn).parameters:
        kwargs["n_jobs"] = int(n_jobs)
    t0 = time.time()
    F_tr = fn(text_tr.tolist(), **kwargs)
    F_va = fn(text_va.tolist(), **kwargs)
    if not isinstance(F_tr, pd.DataFrame) or not isinstance(F_va, pd.DataFrame):
        raise TypeError("semantic_features must return pandas.DataFrame")
    cols = getattr(cs, "SEMANTIC_COLUMNS", None)
    if cols is not None:
        cols = list(cols)
        missing = [c for c in cols if c not in F_tr.columns]
        if missing:
            raise ValueError(f"SEMANTIC_COLUMNS missing from frame: {missing[:5]}")
        F_tr = F_tr[cols]
        F_va = F_va[cols]
    if list(F_tr.columns) != list(F_va.columns):
        raise ValueError("train/val semantic columns differ")
    if len(F_tr) != len(text_tr) or len(F_va) != len(text_va):
        raise ValueError("semantic feature rows do not align with texts")
    vals_tr = F_tr.to_numpy(dtype=np.float64)
    vals_va = F_va.to_numpy(dtype=np.float64)
    if not np.isfinite(vals_tr).all() or not np.isfinite(vals_va).all():
        raise ValueError("non-finite semantic feature values")
    meta_by_col = {}
    pred_meta = getattr(cs, "PREDICATE_META", None)
    if pred_meta:
        for m in pred_meta:
            pid = str(m.get("id", m.get("col", "")))
            target, direction = None, 0
            tmap = m.get("targets")
            if isinstance(tmap, dict) and tmap:
                cand = [t for t in _TARGET_PRIORITY if t in tmap]
                if cand:
                    target = cand[0]
                    direction = int(tmap.get(target, 0))
                meta_targets = {str(k): int(v) for k, v in tmap.items()}
            else:
                meta_targets = {}
                for key in ("target", "target_label", "expected_target", "label", "task"):
                    if key in m:
                        v = m[key]
                        target = v if isinstance(v, str) else LABELS[int(v)]
                        break
            meta_by_col[pid] = {
                "target_label": target,
                "direction": direction,
                "targets": meta_targets,
                "provenance": m.get("provenance", getattr(cs, "VERSION", None)),
                "kind": m.get("kind"),
                "family": m.get("family"),
            }
    for c in F_tr.columns:
        meta_by_col.setdefault(str(c), {"target_label": None, "direction": 0, "targets": {}})
    info = {
        "module": module_name,
        "module_version": str(getattr(cs, "VERSION", "unknown")),
        "module_file": str(Path(cs.__file__).relative_to(ROOT)),
        "module_sha256": _sha256_file(Path(cs.__file__)),
        "n_raw_columns": int(F_tr.shape[1]),
        "raw_columns": [str(c) for c in F_tr.columns],
        "raw_meta": {str(k): v for k, v in meta_by_col.items()},
        "n_jobs": int(kwargs.get("n_jobs", 1)),
        "extract_s": round(time.time() - t0, 2),
        "is_fallback": module_name.endswith("fallback"),
    }
    return F_tr, F_va, info


# --------------------------------------------------------------------------
# semantic block (<=60 cols, tree predicates only; rare -> rule layer)
# --------------------------------------------------------------------------
AGG_TOKENS = {}


def _semantic_block_select_individual(
    H_tr: np.ndarray, tree_idx: list[int], targets: list[str],
    y_tr: np.ndarray, oof_prob_tr: np.ndarray, n_take: int,
) -> list[dict]:
    """Round-robin per primary task: top tree predicates by MI with OOF residual bins.

    Uses train labels only (residual = y - base_oof_prob); never val.
    """
    if n_take <= 0:
        return []
    residual = y_tr.astype(np.float64) - oof_prob_tr
    n = H_tr.shape[0]
    idx_by_task = {t: [j for j in tree_idx if targets[j] == t] for t in PRIMARY}
    per_class_mi, per_class_order = {}, {}
    for task_i, task in enumerate(PRIMARY):
        idx = idx_by_task[task]
        if not idx:
            per_class_mi[task], per_class_order[task] = None, np.array([], dtype=int)
            continue
        bins = rx._residual_bin_ids(residual[:, task_i])
        X = sp.csr_matrix(H_tr[:, idx])
        mi = rx._mi_feature_vs_bins(X.T.tocsr(), bins, n, n_bins=4)
        per_class_mi[task] = mi
        per_class_order[task] = np.argsort(-mi)
    selected, seen = [], set()
    pointers = {t: 0 for t in PRIMARY}
    while len(selected) < n_take:
        progressed = False
        for task in PRIMARY:
            order = per_class_order[task]
            idx = idx_by_task[task]
            if order.size == 0:
                continue
            p = pointers[task]
            while p < order.size and int(idx[int(order[p])]) in seen:
                p += 1
            pointers[task] = p
            if p >= order.size:
                continue
            k = int(order[p])
            j = int(idx[k])
            pointers[task] = p + 1
            seen.add(j)
            selected.append({
                "col_index": j,
                "selected_for_task": task,
                "mi": float(per_class_mi[task][k]),
                "mi_rank_within_task": int(p),
            })
            progressed = True
            if len(selected) >= n_take:
                break
        if not progressed:
            break
    return selected


def build_semantic_block(
    F_tr: pd.DataFrame, F_va: pd.DataFrame, sem_info: dict,
    y_tr: np.ndarray, oof_prob_tr: np.ndarray, *,
    max_cols: int = MAX_SEM_COLS, min_tree_support: int = UNUSED_RARE_SUPPORT,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Select <=60 tree columns for the residual stage; route rare cols to rules.

    * eligibility: predicate target label must be one of the 4 primary tasks
      (the residual stage predicts only the primary tasks; others recorded).
    * train support < min_tree_support -> rare (rule layer only, never tree).
    * if eligible tree predicates <= max_cols: use them all (identity block);
    * else: 2 aggregate cols per primary task (any-hit, log1p predicate count)
      + top (max_cols - 8) single predicates by train-OOF residual MI (round
      robin across tasks; selection mined on train only).
    """
    cols = [str(c) for c in F_tr.columns]
    raw_meta = sem_info.get("raw_meta", {})
    targets = [raw_meta.get(c, {}).get("target_label") for c in cols]
    H_tr = F_tr.to_numpy(dtype=np.float64)
    H_va = F_va.to_numpy(dtype=np.float64)
    supports = (H_tr > 0).sum(axis=0).astype(np.int64)

    eligible_idx = [j for j, t in enumerate(targets) if t in PRIMARY]
    ineligible = [cols[j] for j in range(len(cols)) if j not in set(eligible_idx)]
    tree_idx = [j for j in eligible_idx if int(supports[j]) >= min_tree_support]
    rare_idx = [j for j in eligible_idx if int(supports[j]) < min_tree_support]
    rare_cols = [cols[j] for j in rare_idx]

    if len(tree_idx) <= max_cols:
        sel_idx = tree_idx
        block_tr = pd.DataFrame(H_tr[:, sel_idx].astype(np.float32),
                                columns=[cols[j] for j in sel_idx])
        block_va = pd.DataFrame(H_va[:, sel_idx].astype(np.float32),
                                columns=[cols[j] for j in sel_idx])
        mode = "identity_all_tree_predicates"
        individual_meta: list[dict] = []
    else:
        n_agg = 2 * N_TASKS
        n_take = max_cols - n_agg
        sel_meta = _semantic_block_select_individual(
            H_tr, tree_idx, targets, y_tr, oof_prob_tr, n_take)
        sel_idx = [m["col_index"] for m in sel_meta]
        individual_meta = [{
            "column": cols[m["col_index"]],
            "selected_for_task": m["selected_for_task"],
            "mi": m["mi"],
            "mi_rank_within_task": m["mi_rank_within_task"],
            "train_support": int(supports[m["col_index"]]),
            "target_label": targets[m["col_index"]],
        } for m in sel_meta]
        agg_cols: dict[str, np.ndarray] = {}
        agg_va: dict[str, np.ndarray] = {}
        for task in PRIMARY:
            idx = [j for j in tree_idx if targets[j] == task]
            if idx:
                sub = H_tr[:, idx]
                hit = (sub > 0).any(axis=1).astype(np.float32)
                weight = np.log1p(sub.sum(axis=1)).astype(np.float32)
                subv = H_va[:, idx]
                hit_v = (subv > 0).any(axis=1).astype(np.float32)
                weight_v = np.log1p(subv.sum(axis=1)).astype(np.float32)
            else:
                hit = np.zeros(len(H_tr), dtype=np.float32)
                weight = hit.copy()
                hit_v = np.zeros(len(H_va), dtype=np.float32)
                weight_v = hit_v.copy()
            agg_cols[f"agg_{task}_hit"] = hit
            agg_cols[f"agg_{task}_weight"] = weight
            agg_va[f"agg_{task}_hit"] = hit_v
            agg_va[f"agg_{task}_weight"] = weight_v
        ind_names = [cols[j] for j in sel_idx]
        block_tr = pd.concat(
            [pd.DataFrame(agg_cols, columns=list(agg_cols)),
             pd.DataFrame(H_tr[:, sel_idx].astype(np.float32), columns=ind_names)],
            axis=1)
        block_va = pd.concat(
            [pd.DataFrame(agg_va, columns=list(agg_va)),
             pd.DataFrame(H_va[:, sel_idx].astype(np.float32), columns=ind_names)],
            axis=1)
        mode = "per_task_aggregates_plus_top_mi_individual_predicates"
    if block_tr.shape[1] > max_cols:
        raise ValueError(f"semantic block has {block_tr.shape[1]} cols > {max_cols}")
    if list(block_va.columns) != list(block_tr.columns):
        raise ValueError("semantic block columns misaligned")
    if not np.isfinite(block_tr.to_numpy()).all() or not np.isfinite(block_va.to_numpy()).all():
        raise ValueError("non-finite semantic block values")
    rare_meta = [{
        "column": cols[j],
        "target_label": targets[j],
        "direction": int(raw_meta.get(cols[j], {}).get("direction", 0) or 0),
        "train_support": int(supports[j]),
        "provenance": raw_meta.get(cols[j], {}).get("provenance"),
        "kind": raw_meta.get(cols[j], {}).get("kind"),
        "family": raw_meta.get(cols[j], {}).get("family"),
        "targets": raw_meta.get(cols[j], {}).get("targets", {}),
    } for j in rare_idx]
    meta = {
        "mode": mode,
        "n_raw_predicates": len(cols),
        "n_eligible_primary": len(eligible_idx),
        "n_ineligible_non_primary": len(ineligible),
        "ineligible_columns": ineligible,
        "n_tree_predicates": len(tree_idx),
        "n_rare_predicates_support_lt_30": len(rare_idx),
        "rare_predicates": rare_meta,
        "train_support_min_tree": int(min(supports[j] for j in tree_idx)) if tree_idx else None,
        "n_semantic_columns": int(block_tr.shape[1]),
        "block_columns": [str(c) for c in block_tr.columns],
        "block_columns_sha256": hashlib.sha256(
            json.dumps([str(c) for c in block_tr.columns]).encode("utf-8")).hexdigest(),
        "individual_selected": individual_meta,
        "selection_data": "train200k labels + train OOF base residuals only (no val)",
        "per_task_column_counts": {
            t: int(sum(1 for j in tree_idx if targets[j] == t)) for t in PRIMARY
        },
    }
    return block_tr, block_va, meta


# --------------------------------------------------------------------------
# lexical control (P3b): same column budget, word/char-bigram residual feats
# --------------------------------------------------------------------------
def build_lexical_control(
    text_tr: np.ndarray, text_va: np.ndarray, y_tr: np.ndarray,
    oof_prob_tr: np.ndarray, n_features: int, *,
    seed: int = SEED, min_df: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Same-budget lexical residual block (binary word tokens + char bigrams).

    Vocabulary and MI selection use train200k only (residual = y - base_oof_prob);
    no val labels or val texts influence selection. Selected features are
    round-robin across the 4 primary tasks by MI with residual bins.
    """
    t0 = time.time()
    n = len(text_tr)
    w_vec = CountVectorizer(
        analyzer="word", token_pattern=r"[a-z0-9]+", lowercase=True, binary=True,
        min_df=min_df, max_features=2000, dtype=np.float32)
    c_vec = CountVectorizer(
        analyzer="char", ngram_range=(2, 2), lowercase=True, binary=True,
        min_df=min_df, max_features=1000, dtype=np.float32)
    Xw_tr = w_vec.fit_transform(text_tr)
    Xc_tr = c_vec.fit_transform(text_tr)
    Xw_va = w_vec.transform(text_va)
    Xc_va = c_vec.transform(text_va)
    X_tr = sp.hstack([Xw_tr, Xc_tr], format="csr")
    X_va = sp.hstack([Xw_va, Xc_va], format="csr")
    names = ([f"w:{t}" for t in w_vec.get_feature_names_out()]
             + [f"c:{t}" for t in c_vec.get_feature_names_out()])
    XT = X_tr.T.tocsr()
    residual = y_tr.astype(np.float64) - oof_prob_tr
    per_class_mi, per_class_order = [], []
    for task_i in range(N_TASKS):
        bins = rx._residual_bin_ids(residual[:, task_i])
        mi = rx._mi_feature_vs_bins(XT, bins, n, n_bins=4)
        per_class_mi.append(mi)
        per_class_order.append(np.argsort(-mi))
    selected: list[int] = []
    selected_meta: list[dict] = []
    seen: set[int] = set()
    pointers = [0] * N_TASKS
    while len(selected) < n_features:
        progressed = False
        for task_i in range(N_TASKS):
            order = per_class_order[task_i]
            p = pointers[task_i]
            while p < order.size and int(order[p]) in seen:
                p += 1
            pointers[task_i] = p
            if p >= order.size:
                continue
            f = int(order[p])
            pointers[task_i] = p + 1
            seen.add(f)
            selected.append(f)
            selected_meta.append({
                "feature": names[f],
                "selected_for_task": PRIMARY[task_i],
                "mi_rank_within_task": int(p),
                "mi": float(per_class_mi[task_i][f]),
                "train_hit_rate": float(X_tr[:, f].sum() / n),
            })
            progressed = True
            if len(selected) >= n_features:
                break
        if not progressed:
            break
    if len(selected) < n_features:
        raise ValueError(f"only {len(selected)}/{n_features} lexical features available")
    col_names = [m["feature"] for m in selected_meta]
    lex_tr = pd.DataFrame(X_tr[:, selected].toarray().astype(np.float32), columns=col_names)
    lex_va = pd.DataFrame(X_va[:, selected].toarray().astype(np.float32), columns=col_names)
    meta = {
        "n_features": int(len(selected)),
        "vocab_word": int(Xw_tr.shape[1]),
        "vocab_char_bigram": int(Xc_tr.shape[1]),
        "selected": selected_meta,
        "min_df": int(min_df),
        "vectorizer_fit": "train200k only",
        "selection_data": "train200k labels + train OOF base residuals only (no val)",
        "residual_bins": "r = y - p_base_oof; digitize at [-0.5, 0.0, 0.5] (4 bins)",
        "note": "same column budget as semantic block; non-nested selection "
                "(selection mined on full train OOF residuals; disclosed as limitation)",
        "build_s": round(time.time() - t0, 2),
    }
    return lex_tr, lex_va, meta


def shuffle_rows(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


# --------------------------------------------------------------------------
# points, residual fitting and Civil gates
# --------------------------------------------------------------------------
def point4(y_va: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> dict:
    return ev.evaluate_multilabel(
        y_va, prob, thresholds=thresholds, labels=PRIMARY)


def point_tox(y_va: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> dict:
    return ev.evaluate_multilabel(
        y_va[:, [0]], prob[:, [0]], thresholds=[float(thresholds[0])], labels=["toxicity"])


def fit_residual(
    name: str, df_tr: pd.DataFrame, df_va: pd.DataFrame, *,
    y_tr: np.ndarray, oof_logits: np.ndarray, y_va: np.ndarray,
    base_val_logits: np.ndarray, seed: int = SEED, n_estimators: int | None = None,
) -> dict:
    t0 = time.time()
    cfg = {**RES_CFG_BASE, "seed": int(seed)}
    if n_estimators is not None:
        cfg["n_estimators"] = int(n_estimators)
    stage = ch.ResidualStage(cfg).fit(df_tr, y_tr, oof_logits)
    val_logits, val_prob = stage.predict_components(df_va, base_val_logits)
    th = ev.select_thresholds_multilabel(y_va, val_prob)
    p4 = point4(y_va, val_prob, th)
    ptox = point_tox(y_va, val_prob, th)
    dt = round(time.time() - t0, 2)
    log(f"  [{name}] fit+predict {dt}s toxAP={ptox['metrics']['mAP']:.5f} "
        f"4macroAP={p4['metrics']['mAP']:.5f} macroF1={p4['metrics']['macro_f1']:.5f}")
    return {
        "val_logits": val_logits,
        "val_prob": val_prob.astype(np.float64),
        "thresholds": th,
        "point4": p4,
        "point_tox": ptox,
        "fit_s": dt,
        "audit": stage.audit(),
        "config": cfg,
    }


def judge_civil_p1(tox_paired: dict, task4_paired: dict, *,
                   min_effect: float = 0.01, guardrail_floor: float = -0.01) -> dict:
    """Annex B §5 P1 mechanics on paired deltas (val diagnostic only).

    Primary: Δtoxicity PR-AUC (mAP on the toxicity-only matrix); requires
    CI lower > 0 and delta >= max(min_effect, MDE80). Guardrails: 4-task
    macro-PR-AUC and 4-task macro-F1 Δ CI lower >= guardrail_floor.
    """
    d = tox_paired["delta"]["mAP"]
    lo = tox_paired["ci_low"]["mAP"]
    mde = tox_paired["mde80"]["mAP"]
    macro_ap_lo = task4_paired["ci_low"]["mAP"]
    macro_f1_lo = task4_paired["ci_low"]["macro_f1"]
    checks = {
        "tox_ap_ci_lower_gt_zero": bool(lo > 0.0),
        "tox_ap_delta_ge_min_effect": bool(d >= min_effect),
        "tox_ap_delta_ge_mde80": bool(d >= mde),
        "tox_ap_delta_ge_max_min_effect_mde80": bool(d >= max(min_effect, mde)),
        "guardrail_4task_macro_pr_auc_ci_lower": bool(macro_ap_lo >= guardrail_floor),
        "guardrail_4task_macro_f1_ci_lower": bool(macro_f1_lo >= guardrail_floor),
    }
    passed = bool(
        checks["tox_ap_ci_lower_gt_zero"]
        and checks["tox_ap_delta_ge_max_min_effect_mde80"]
        and checks["guardrail_4task_macro_pr_auc_ci_lower"]
        and checks["guardrail_4task_macro_f1_ci_lower"])
    return {
        "gate": "P1_civil",
        "passed": passed,
        "primary_metric": "toxicity_pr_auc",
        "min_effect": min_effect,
        "checks": checks,
        "guardrails": {
            "four_task_macro_pr_auc": {
                "delta": float(task4_paired["delta"]["mAP"]),
                "ci_low": float(macro_ap_lo),
                "ci_high": float(task4_paired["ci_high"]["mAP"]),
            },
            "four_task_macro_f1": {
                "delta": float(task4_paired["delta"]["macro_f1"]),
                "ci_low": float(macro_f1_lo),
                "ci_high": float(task4_paired["ci_high"]["macro_f1"]),
            },
        },
        "note": "VAL discovery diagnostic only; confirmation requires pristine test single read.",
    }


def judge_civil_acceptance(tox_paired: dict, task4_paired: dict, *,
                           ci_floor: float = -0.005,
                           guardrail_floor: float = -0.01) -> dict:
    """Discovery acceptance analogue: Δtox-AP > 0, CI lower > -0.005, guardrails."""
    d = tox_paired["delta"]["mAP"]
    lo = tox_paired["ci_low"]["mAP"]
    macro_ap_lo = task4_paired["ci_low"]["mAP"]
    macro_f1_lo = task4_paired["ci_low"]["macro_f1"]
    checks = {
        "delta_point_gt_zero": bool(d > 0.0),
        "ci_lower_gt_floor": bool(lo > ci_floor),
        "ci_floor": ci_floor,
        "guardrail_4task_macro_pr_auc_ci_lower": bool(macro_ap_lo >= guardrail_floor),
        "guardrail_4task_macro_f1_ci_lower": bool(macro_f1_lo >= guardrail_floor),
    }
    passed = bool(
        checks["delta_point_gt_zero"] and checks["ci_lower_gt_floor"]
        and checks["guardrail_4task_macro_pr_auc_ci_lower"]
        and checks["guardrail_4task_macro_f1_ci_lower"])
    return {"gate": "acceptance_civil", "passed": passed, "checks": checks}


def _model_block(rec: dict, extra: dict | None = None) -> dict:
    out = {
        "thresholds": [float(x) for x in rec["thresholds"]],
        "thresholds_hash": ev.threshold_vector_hash(rec["thresholds"]),
        "point4": rec["point4"],
        "point_toxicity": rec["point_tox"],
        "fit_s": rec["fit_s"],
        "config": rec["config"],
        "audit": rec["audit"],
    }
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------
# fit stage
# --------------------------------------------------------------------------
def run_fit(args) -> dict:
    t_all = time.time()
    state_dir = Path(args.cache_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    log("Civil residual candidate v1 fit; test never read")
    text_tr, text_va, y_tr, y_va = load_primary_data()
    n_tr, n_va = len(text_tr), len(text_va)
    log(f"loaded train={n_tr} val={n_va} primary={PRIMARY}")

    base = load_base_assets(y_va)
    base_prob = base["val_prob_primary"]
    base_th = base["thresholds_primary"]
    base_val_logits = ch.prob_to_logit(base_prob)
    log(f"base {BASE_ID} verified: toxAP={base['point_tox']['metrics']['mAP']:.6f} "
        f"4macroAP={base['point4']['metrics']['mAP']:.6f} "
        f"macroF1={base['point4']['metrics']['macro_f1']:.6f}")

    oof_prob, oof_meta = load_train_oof(y_tr, n_tr)
    oof_logits = ch.prob_to_logit(oof_prob)
    log(f"train OOF source={oof_meta['source']} oof_ap={oof_meta['per_task_oof_ap']}")

    F_tr, F_va, sem_info = load_semantic_raw(
        text_tr, text_va, n_jobs=int(getattr(args, "sem_jobs", 8)))
    log(f"semantic raw features: {F_tr.shape[1]} cols "
        f"({sem_info['module_version']}, {sem_info['extract_s']}s)")
    sem_tr, sem_va, sem_block_meta = build_semantic_block(
        F_tr, F_va, sem_info, y_tr, oof_prob)
    log(f"semantic block: {sem_tr.shape[1]} cols mode={sem_block_meta['mode']} "
        f"tree={sem_block_meta['n_tree_predicates']} rare={sem_block_meta['n_rare_predicates_support_lt_30']}")

    seeds = [int(x) for x in str(args.seeds).split(",") if str(x).strip()]
    if SEED not in seeds:
        seeds = [SEED, *seeds]
    fitted: dict[str, dict] = {}
    prob_store: dict[str, np.ndarray] = {}
    t0 = time.time()
    for s in seeds:
        rec = fit_residual(
            f"semantic_residual_seed{s}", sem_tr, sem_va, y_tr=y_tr,
            oof_logits=oof_logits, y_va=y_va, base_val_logits=base_val_logits,
            seed=s, n_estimators=int(args.trees))
        fitted[f"semantic_seed{s}"] = rec
        prob_store[f"semantic_s{s}"] = rec["val_prob"].astype(np.float32)
        prob_store[f"semantic_logits_s{s}"] = rec["val_logits"].astype(np.float32)
    cand = fitted[f"semantic_seed{SEED}"]
    log(f"semantic residual seeds done in {round(time.time() - t0, 1)}s")

    # ---- same-budget lexical control (P3b) --------------------------------
    n_cols = int(sem_tr.shape[1])
    log(f"lexical control: budget={n_cols} cols (word tokens + char bigrams)")
    lex_tr, lex_va, lex_meta = build_lexical_control(
        text_tr, text_va, y_tr, oof_prob, n_cols, seed=SEED)
    lex_rec = fit_residual(
        "lexical_control", lex_tr, lex_va, y_tr=y_tr, oof_logits=oof_logits,
        y_va=y_va, base_val_logits=base_val_logits, seed=SEED,
        n_estimators=int(args.trees))
    prob_store["lexical"] = lex_rec["val_prob"].astype(np.float32)
    prob_store["lexical_logits"] = lex_rec["val_logits"].astype(np.float32)

    # ---- placebo: row-shuffled semantic block (P3c) -----------------------
    pseeds = [int(x) for x in str(args.placebo_seeds).split(",") if str(x).strip()]
    placebos = {}
    for ps in pseeds:
        tr_sh = shuffle_rows(sem_tr, ps)
        va_sh = shuffle_rows(sem_va, ps + 1000)
        rec = fit_residual(
            f"placebo_seed{ps}", tr_sh, va_sh, y_tr=y_tr, oof_logits=oof_logits,
            y_va=y_va, base_val_logits=base_val_logits, seed=SEED,
            n_estimators=int(args.trees))
        placebos[str(ps)] = {
            "thresholds": [float(x) for x in rec["thresholds"]],
            "thresholds_hash": ev.threshold_vector_hash(rec["thresholds"]),
            "point4": rec["point4"],
            "point_toxicity": rec["point_tox"],
            "fit_s": rec["fit_s"],
        }
        prob_store[f"placebo_{ps}"] = rec["val_prob"].astype(np.float32)

    # ---- rare-predicate rule layer (support<30) ---------------------------
    rare_meta = sem_block_meta["rare_predicates"]
    rule_audit = {"n_rules": 0, "n_accepted": 0, "rules": [], "note": "no rare primary predicates"}
    rule_th = cand["thresholds"]
    rule_point4 = cand["point4"]
    rule_point_tox = cand["point_tox"]
    rule_accepted = False
    if rare_meta:
        pos_rare = [r for r in rare_meta if int(r.get("direction", 1)) >= 0]
        neg_rare = [r for r in rare_meta if int(r.get("direction", 1)) < 0]
        if pos_rare:
            rare_cols = [r["column"] for r in pos_rare]
            raw_tr = F_tr[rare_cols].to_numpy(np.float32)
            raw_va = F_va[rare_cols].to_numpy(np.float32)
            rare_tags_tr = pd.DataFrame(raw_tr, columns=rare_cols)
            rare_tags_va = pd.DataFrame(raw_va, columns=rare_cols)
            specs = [
                ch.RuleSpec(
                    rule_id=f"rare::{r['column']}",
                    class_index=PRIMARY.index(r["target_label"]),
                    hit_col=r["column"], direction=1, mode="bias",
                    min_support=1, max_support_exclusive=UNUSED_RARE_SUPPORT,
                    min_precision=0.5, min_lift=2.0,
                    note=f"C3 rare predicate routed to rule layer (support<{UNUSED_RARE_SUPPORT})")
                for r in pos_rare
            ]
            rl = ch.RuleLayer(specs, n_classes=N_TASKS)
            rule_audit = rl.fit(y_tr, rare_tags_tr)
            if neg_rare:
                rule_audit["negative_direction_rare_excluded"] = [
                    r["column"] for r in neg_rare]
            rule_logits = rl.apply(cand["val_logits"], rare_tags_va)
            rule_prob = ch.logit_to_prob(rule_logits)
            rule_th = ev.select_thresholds_multilabel(y_va, rule_prob)
            rule_point4 = point4(y_va, rule_prob, rule_th)
            rule_point_tox = point_tox(y_va, rule_prob, rule_th)
            rule_accepted = bool(rule_audit["n_accepted"] > 0)
            prob_store["candidate_rule"] = rule_prob.astype(np.float32)
            prob_store["candidate_rule_logits"] = rule_logits.astype(np.float32)
        else:
            rule_audit = {
                "n_rules": 0, "n_accepted": 0, "rules": [],
                "note": "rare predicates are all negative-direction; not routed to bias rules",
                "negative_direction_rare_excluded": [r["column"] for r in neg_rare],
            }

    # ---- selection counter / state ----------------------------------------
    sel = ch.SelectionCounter()
    sel.record("baseline_models_fit", 0, {
        "note": f"reused C2 frozen {BASE_ID}; train OOF source={oof_meta['source']}"})
    sel.record("feature_sets_compared", 1 + 1 + len(pseeds), {
        "semantic": "C3 civil_semantic block",
        "controls": ["lexical_same_budget", *(f"placebo_shuffled_seed{p}" for p in pseeds)]})
    sel.record("configs_compared", 1 + 1 + len(pseeds) + (1 if rare_meta else 0), {
        "note": "semantic residual + lexical + placebo seeds + optional rule layer"})
    sel.record("residual_configs_fit",
               len(seeds) + 1 + len(pseeds), {
                   "note": "candidate seeds + lexical + placebo seeds"})
    sel.record("rule_specs_evaluated", len(rare_meta),
               {"rare_predicates": [r["column"] for r in rare_meta]})
    sel.record("semantic_predicate_versions_evaluated", 1,
               {"version": sem_info["module_version"],
                "module_sha256": sem_info["module_sha256"]})
    sel.record("architecture_versions", 1, {"note": "residual stage (XGB base_margin) on C3 semantic block"})
    sel.record("candidate_rounds", 0, {"note": "first Civil residual candidate (v1 label)"})

    state = {
        "schema": "campaign2.civil.residual_v1.fit",
        "generated_utc": ch.now_utc(),
        "harness_version": ch.HARNESS_VERSION,
        "base": {
            "id": base["id"],
            "thresholds_primary": [float(x) for x in base_th],
            "thresholds_hash_primary": base["thresholds_hash_primary"],
            "frozen_thresholds_all7": base["frozen_thresholds_all7"],
            "val_prob7_sha256": base["val_prob7_sha256"],
            "point4": base["point4"],
            "point_toxicity": base["point_tox"],
            "checks_vs_c2": base["checks_vs_c2"],
            "freeze_schema": base["freeze_schema"],
            "train_oof": oof_meta,
        },
        "semantic": {
            "module": sem_info["module"],
            "version": sem_info["module_version"],
            "module_file": sem_info["module_file"],
            "module_sha256": sem_info["module_sha256"],
            "n_raw_columns": sem_info["n_raw_columns"],
            "n_jobs": sem_info["n_jobs"],
            "is_fallback": sem_info["is_fallback"],
            "extract_s": sem_info["extract_s"],
            "raw_meta": sem_info["raw_meta"],
            "block": sem_block_meta,
        },
        "residual_config": {**RES_CFG_BASE,
                            "n_estimators": int(args.trees)},
        "seeds": seeds,
        "models": {
            "semantic_residual": _model_block(cand, {"seed": SEED}),
            **{f"semantic_residual_seed{s}": _model_block(fitted[f"semantic_seed{s}"], {"seed": s})
               for s in seeds if s != SEED},
            "lexical_control": _model_block(lex_rec, {
                "seed": SEED, "n_features": lex_meta["n_features"],
                "meta": lex_meta}),
            "placebo": placebos,
            "rule_layer": {
                "audit": rule_audit,
                "thresholds": [float(x) for x in rule_th],
                "thresholds_hash": ev.threshold_vector_hash(rule_th),
                "point4": rule_point4,
                "point_toxicity": rule_point_tox,
                "accepted_rules_present": rule_accepted,
                "note": "candidate + rare-predicate logit bias (support<30)",
            },
        },
        "selection_count": sel.to_dict(),
        "discipline": {
            "test_labels_read": False,
            "test_downloaded": False,
            "test_file_never_opened_by_this_script": True,
            "val_dedup_rows": int(n_va),
            "train_rows": int(n_tr),
            "val_reused_for_discovery": True,
            "val_thresholds_optimistic": True,
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "fit_runtime_s": round(time.time() - t_all, 2),
    }
    np.savez(state_dir / "fit_arrays.npz",
             base_val_prob=base_prob.astype(np.float32), **prob_store)
    _json_dump(state_dir / "fit_state.json", state)
    log(f"fit stage done in {state['fit_runtime_s']}s -> {state_dir}")
    return state


# --------------------------------------------------------------------------
# eval stage
# --------------------------------------------------------------------------
ALL_METRICS = list(ev.MULTILABEL_METRICS)
TOX_METRICS = ["mAP", "macro_f1", "macro_auc"]
FAST_METRICS = ["macro_f1", "micro_f1"]


def run_eval(args) -> dict:
    t_all = time.time()
    state_dir = Path(args.cache_dir)
    state = json.loads((state_dir / "fit_state.json").read_text())
    arrs = np.load(state_dir / "fit_arrays.npz")
    _, _, _, y_va = load_primary_data()
    n = len(y_va)
    if getattr(args, "max_val", None):
        n = min(int(args.max_val), n)
        y_va = y_va[:n]
    base_p = arrs["base_val_prob"][:n].astype(np.float64)
    base_th = np.asarray(state["base"]["thresholds_primary"], dtype=np.float64)
    B = int(args.bootstrap)
    seed_b = int(args.bootstrap_seed)
    log(f"eval: val n={n} B={B} seed={seed_b} primary=toxicity PR-AUC")

    def prob(key: str) -> np.ndarray:
        return arrs[key][:n].astype(np.float64)

    def th_of(key: str) -> np.ndarray:
        return np.asarray(state["models"][key]["thresholds"], dtype=np.float64)

    def paired_tox(pa, pb, tha, thb, label):
        t0 = time.time()
        out = ev.paired_delta_multilabel(
            y_va[:, [0]], pa[:, [0]], pb[:, [0]],
            thresholds_a=[float(tha[0])], thresholds_b=[float(thb[0])],
            metric="mAP", metrics=TOX_METRICS, labels=["toxicity"], B=B, seed=seed_b)
        log(f"  [{label}] toxAP Δ={out['delta']['mAP']:+.5f} "
            f"[{out['ci_low']['mAP']:+.5f},{out['ci_high']['mAP']:+.5f}] "
            f"ΔmacroF1={out['delta']['macro_f1']:+.5f} ({round(time.time()-t0,1)}s)")
        return out

    def paired_4task(pa, pb, tha, thb, label, metrics=None, primary="mAP"):
        t0 = time.time()
        out = ev.paired_delta_multilabel(
            y_va, pa, pb, thresholds_a=tha, thresholds_b=thb,
            metric=primary, metrics=list(metrics or ALL_METRICS),
            labels=PRIMARY, B=B, seed=seed_b)
        key = "mAP" if "mAP" in out["delta"] else "macro_f1"
        log(f"  [{label}] 4-task Δ{key}={out['delta'][key]:+.5f} "
            f"[{out['ci_low'][key]:+.5f},{out['ci_high'][key]:+.5f}] "
            f"ΔmacroF1={out['delta']['macro_f1']:+.5f} ({round(time.time()-t0,1)}s)")
        return out

    cand_p = prob("semantic_s42")
    cand_th = th_of("semantic_residual")
    comparisons: dict = {}

    # ---- P3(a): candidate vs base (all metrics) ---------------------------
    main_tox = paired_tox(cand_p, base_p, cand_th, base_th,
                          "candidate - base (tox)")
    main_4 = paired_4task(cand_p, base_p, cand_th, base_th,
                          "candidate - base (4-task)")
    comparisons["candidate_vs_base"] = {"toxicity": main_tox, "four_task": main_4}

    # per-task AP/F1/AUC paired (candidate vs base), toxicity-style 1-col calls
    per_task = {}
    base_p4 = state["base"]["point4"]
    cand_p4 = state["models"]["semantic_residual"]["point4"]
    for j, task in enumerate(PRIMARY):
        o = ev.paired_delta_multilabel(
            y_va[:, [j]], cand_p[:, [j]], base_p[:, [j]],
            thresholds_a=[float(cand_th[j])], thresholds_b=[float(base_th[j])],
            metric="mAP", metrics=TOX_METRICS, labels=[task], B=B, seed=seed_b)
        per_task[task] = {
            "base_ap": base_p4["per_class_ap"][task],
            "candidate_ap": cand_p4["per_class_ap"][task],
            "delta_ap": o["delta"]["mAP"],
            "ap_ci_low": o["ci_low"]["mAP"],
            "ap_ci_high": o["ci_high"]["mAP"],
            "ap_mde80": o["mde80"]["mAP"],
            "ap_p_two_sided": o["p_two_sided"]["mAP"],
            "base_f1": base_p4["per_class_f1"][task],
            "candidate_f1": cand_p4["per_class_f1"][task],
            "delta_f1": o["delta"]["macro_f1"],
            "f1_ci_low": o["ci_low"]["macro_f1"],
            "f1_ci_high": o["ci_high"]["macro_f1"],
            "delta_auc": o["delta"]["macro_auc"],
            "auc_ci_low": o["ci_low"]["macro_auc"],
            "auc_ci_high": o["ci_high"]["macro_auc"],
            "base_threshold": float(base_th[j]),
            "candidate_threshold": float(cand_th[j]),
        }
        log(f"  [per-task {task}] ΔAP={o['delta']['mAP']:+.5f} "
            f"[{o['ci_low']['mAP']:+.5f},{o['ci_high']['mAP']:+.5f}] "
            f"ΔF1={o['delta']['macro_f1']:+.5f}")

    # ---- rule-layer increment (if any accepted) ---------------------------
    rule_inc = None
    if state["models"]["rule_layer"].get("accepted_rules_present"):
        rp = prob("candidate_rule")
        rth = np.asarray(state["models"]["rule_layer"]["thresholds"], dtype=np.float64)
        r_tox = paired_tox(rp, cand_p, rth, cand_th, "candidate+rule - candidate (tox)")
        r_4 = paired_4task(rp, cand_p, rth, cand_th,
                           "candidate+rule - candidate (4-task fast)",
                           metrics=FAST_METRICS, primary="macro_f1")
        rule_inc = {"toxicity": r_tox, "four_task_fast": r_4,
                    "point4_with_rule": state["models"]["rule_layer"]["point4"]}
        comparisons["rule_increment"] = rule_inc

    # ---- P3(b): same-budget lexical control -------------------------------
    lex_p = prob("lexical")
    lex_th = th_of("lexical_control")
    lex_vs_base_tox = paired_tox(lex_p, base_p, lex_th, base_th,
                                 "lexical - base (tox)")
    lex_vs_base_4 = paired_4task(lex_p, base_p, lex_th, base_th,
                                 "lexical - base (4-task)")
    sem_vs_lex_tox = paired_tox(cand_p, lex_p, cand_th, lex_th,
                                "semantic - lexical (tox)")
    sem_vs_lex_4 = paired_4task(cand_p, lex_p, cand_th, lex_th,
                                "semantic - lexical (4-task)")
    comparisons["lexical_vs_base"] = {"toxicity": lex_vs_base_tox, "four_task": lex_vs_base_4}
    comparisons["P3b_semantic_vs_lexical"] = {
        "toxicity": sem_vs_lex_tox, "four_task": sem_vs_lex_4}

    # ---- P3(c): placebo shuffled semantic block ---------------------------
    placebo_res = {}
    for ps in state["models"]["placebo"]:
        pth = np.asarray(state["models"]["placebo"][ps]["thresholds"], dtype=np.float64)
        o_tox = paired_tox(prob(f"placebo_{ps}"), base_p, pth, base_th,
                           f"placebo seed{ps} - base (tox)")
        o_4 = paired_4task(prob(f"placebo_{ps}"), base_p, pth, base_th,
                           f"placebo seed{ps} - base (4-task fast)",
                           metrics=FAST_METRICS, primary="macro_f1")
        comparisons[f"placebo_{ps}_vs_base"] = {"toxicity": o_tox, "four_task_fast": o_4}
        placebo_res[ps] = {
            "tox_ap_delta": o_tox["delta"]["mAP"],
            "tox_ap_ci_low": o_tox["ci_low"]["mAP"],
            "tox_ap_ci_high": o_tox["ci_high"]["mAP"],
            "tox_ap_mde80": o_tox["mde80"]["mAP"],
            "four_task_macro_f1_delta": o_4["delta"]["macro_f1"],
            "significantly_positive": bool(o_tox["ci_low"]["mAP"] > 0),
            "le_zero": bool(o_tox["delta"]["mAP"] <= 0),
        }
    pvals = [v["tox_ap_delta"] for v in placebo_res.values()]
    placebo_summary = {
        "seeds": [int(s) for s in placebo_res],
        "per_seed": placebo_res,
        "mean_tox_ap_delta": float(np.mean(pvals)),
        "n_positive": int(sum(1 for v in pvals if v > 0)),
        "n_significantly_positive": int(sum(
            1 for v in placebo_res.values() if v["significantly_positive"])),
        "no_significant_positive": bool(all(
            not v["significantly_positive"] for v in placebo_res.values())),
        "all_le_zero": bool(all(v["le_zero"] for v in placebo_res.values())),
        "definition": "row-shuffled semantic block independently on train and val "
                      "(same residual config); placebo expected ≈ 0 vs base",
    }

    # ---- multi-seed robustness (annex P4) ---------------------------------
    seed_deltas = {"42": {
        "tox_ap_delta": main_tox["delta"]["mAP"],
        "tox_ap_ci_low": main_tox["ci_low"]["mAP"],
        "tox_ap_ci_high": main_tox["ci_high"]["mAP"],
        "tox_ap_mde80": main_tox["mde80"]["mAP"],
        "four_task_macro_ap_delta": main_4["delta"]["mAP"],
        "four_task_macro_f1_delta": main_4["delta"]["macro_f1"],
    }}
    for s in state["seeds"]:
        if s == SEED:
            continue
        key = f"semantic_residual_seed{s}"
        sp_th = th_of(key)
        o_tox = paired_tox(prob(f"semantic_s{s}"), base_p, sp_th, base_th,
                           f"candidate seed{s} - base (tox)")
        o_4 = paired_4task(prob(f"semantic_s{s}"), base_p, sp_th, base_th,
                           f"candidate seed{s} - base (4-task fast)",
                           metrics=FAST_METRICS, primary="macro_f1")
        comparisons[f"candidate_seed{s}_vs_base"] = {"toxicity": o_tox, "four_task_fast": o_4}
        seed_deltas[str(s)] = {
            "tox_ap_delta": o_tox["delta"]["mAP"],
            "tox_ap_ci_low": o_tox["ci_low"]["mAP"],
            "tox_ap_ci_high": o_tox["ci_high"]["mAP"],
            "tox_ap_mde80": o_tox["mde80"]["mAP"],
            "four_task_macro_ap_delta": o_4["delta"]["mAP"] if "mAP" in o_4["delta"] else None,
            "four_task_macro_f1_delta": o_4["delta"]["macro_f1"],
        }
    sd = [seed_deltas[str(s)]["tox_ap_delta"] for s in state["seeds"]]
    multi_seed = {
        "seeds": state["seeds"],
        "per_seed": seed_deltas,
        "n_positive": int(sum(1 for d in sd if d > 0)),
        "n_total": len(sd),
        "mean_tox_ap_delta": float(np.mean(sd)),
        "p4_pass": bool(sum(1 for d in sd if d > 0) >= 2 and float(np.mean(sd)) > 0),
        "p4_rule": "annex B §5 P4: >=2/3 seeds Δ>0 and mean>0",
    }

    # ---- gates -------------------------------------------------------------
    gates = {
        "P3a_ablation_candidate_vs_base": {
            "P1_val": judge_civil_p1(main_tox, main_4),
            "acceptance": judge_civil_acceptance(main_tox, main_4),
        },
        "P3b_semantic_vs_lexical": {
            "P1_val": judge_civil_p1(sem_vs_lex_tox, sem_vs_lex_4),
            "acceptance": judge_civil_acceptance(sem_vs_lex_tox, sem_vs_lex_4),
        },
        "P3c_placebo": placebo_summary,
        "P4_multi_seed": multi_seed,
        "note": "VAL discovery gates only; test pristine and unread. Thresholds selected "
                "on val (discovery policy), so val deltas carry selection optimism.",
    }

    delta = main_tox["delta"]["mAP"]
    ci = main_tox["ci_low"]["mAP"]
    delta_sem_lex = sem_vs_lex_tox["delta"]["mAP"]
    ci_sem_lex = sem_vs_lex_tox["ci_low"]["mAP"]
    candidate_gate = {
        "P1_val_passed": gates["P3a_ablation_candidate_vs_base"]["P1_val"]["passed"],
        "acceptance_passed": gates["P3a_ablation_candidate_vs_base"]["acceptance"]["passed"],
        "min_meaningful_effect": 0.01,
        "delta_toxicity_pr_auc": delta,
        "ci_low": ci,
        "ci_high": main_tox["ci_high"]["mAP"],
        "mde80": main_tox["mde80"]["mAP"],
        "relative_gain": float(delta / state["base"]["point_toxicity"]["metrics"]["mAP"]),
        "P3b_minus_lexical_delta": delta_sem_lex,
        "P3b_minus_lexical_ci_low": ci_sem_lex,
        "tier": (
            "discovery-positive-below-min-effect (suggestive; no run-through claim)"
            if delta > 0 and ci > 0 and delta < 0.01
            else ("run-through-candidate (needs confirmation)" if delta >= 0.01 and ci > 0
                  else "null/negative")),
        "note": "P1 requires Δ≥max(0.01, MDE80)+CI>0 at pristine test; VAL discovery only.",
    }

    result = {
        "schema": "campaign2.civil.residual_v1",
        "generated_utc": ch.now_utc(),
        "harness_version": ch.HARNESS_VERSION,
        "protocol": "Phase 2 Round 4: Civil Comments residual candidate v1 + P3(a/b/c) "
                    "controls; train200k -> dedup val discovery, test labels never read.",
        "dataset": {
            "name": "civil_comments",
            "labels_order": LABELS,
            "primary_tasks": PRIMARY,
            "rare_tasks_descriptive_only": ["severe_toxicity", "threat", "sexual_explicit"],
            "train_rows": state["discipline"]["train_rows"],
            "val_rows": state["discipline"]["val_dedup_rows"],
            "primary_metric": "toxicity PR-AUC (average precision)",
            "secondary_metric": "4-task macro PR-AUC; macro-F1@val thresholds",
            "threshold_policy": "per-target val F1 max over 0.05..0.95 step 0.05; ties -> smallest",
        },
        "base": state["base"],
        "semantic": state["semantic"],
        "residual_config": state["residual_config"],
        "seeds": state["seeds"],
        "models": state["models"],
        "comparisons": comparisons,
        "per_task_candidate_vs_base": per_task,
        "gates": gates,
        "multi_seed": multi_seed,
        "candidate_gate": candidate_gate,
        "selection_count": state["selection_count"],
        "discipline": state["discipline"] | {
            "real_ledger_entries_civil": int(
                ch.ledger_count(ch.LEDGER_PATH, dataset="civil_comments")),
            "real_ledger_file_exists": bool(Path(ch.LEDGER_PATH).exists()),
            "val_rows_evaluated": int(n),
            "test_never_touched": True,
        },
        "bootstrap": {
            "B": B, "seed": seed_b, "shared_resamples": True, "unit": "row (comment; no user IDs)",
            "ci": "percentile 95%", "mde80": "2.8 * SE_delta",
            "engine": "agentxgb.evaluation.paired_delta_multilabel (weighted exact rank metrics)",
        },
        "versions": state["versions"],
        "fit_runtime_s": state["fit_runtime_s"],
        "eval_runtime_s": round(time.time() - t_all, 2),
        "limitations": [
            "train200k is shard-0 stratified sample (not full 1.8M train); confirmation "
            "requires full-train refit + full-train exact dedup re-run before test read",
            "base_margin uses train OOF (fold size smaller than full-train base used for "
            "val probs); residual may partly compensate base calibration differences",
            "val thresholds selected on val (discovery policy) -> point/CI carry selection "
            "optimism; test confirmation must freeze thresholds and read test once",
            "lexical control feature selection is non-nested (MI on full train OOF residuals)",
            "placebo seeds limited; same-support random control left as follow-up",
            "identity_attack is a rare primary task (rate ~0.69%); identity-word semantic "
            "predicates may reproduce annotation bias (annex B §6.2) — aggregate only",
            "severe_toxicity has 0 positives on val -> excluded from macro metrics; "
            "threat/sexual_explicit descriptive only",
            "no user/author ID -> entity-level overlap unobservable; row-level unit assumed",
        ],
    }
    _json_dump(Path(args.out), result)
    log(f"eval stage done in {result['eval_runtime_s']}s -> {args.out}")
    return result


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "eval", "all"], default="all")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--placebo-seeds", default="42,43,44")
    ap.add_argument("--trees", type=int, default=RES_CFG_BASE["n_estimators"])
    ap.add_argument("--sem-jobs", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--cache-dir", default=str(STATE_DIR))
    ap.add_argument("--max-val", type=int, default=None, help="debug only (smoke test eval)")
    args = ap.parse_args(argv)
    out = None
    if args.stage in ("fit", "all"):
        out = run_fit(args)
    if args.stage in ("eval", "all"):
        out = run_eval(args)
    return out


if __name__ == "__main__":
    main()
