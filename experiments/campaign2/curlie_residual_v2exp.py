"""Phase 2 Round 4 — Curlie residual candidate v1: robustness + configs.

Discovery only: full train (566,826) -> validation (161,950); **test is never read**.

What is new vs Round 3 (v0):
  * FULL-TRAIN base OOF logits (566,826 x 14; 2-fold OOF of the exact C2
    B_char_lr recipe, reused from C3 v2 cache ``c3_v2_oof_logits.npy`` and
    validated against C2 cached val probs, max|diff| 2.98e-08) — no train
    subset / base-OOF mismatch.
  * 3 semantic-block configurations (<= 60 input columns):
      A60        : C3 v2 block A = top-60 a-priori v1.1 predicates by
                   train base-OOF residual gain (provenance a_priori_subset;
                   selection mined on train; same scaffold as C3 resid_A).
      AGG34      : Round-3 v0 block = per expected class hit + log1p(count)
                   over 111 train-support>=30 predicates (28 cols) + 6 fixed
                   class-pair interactions.
      HYBRID60   : top-32 predicates from A60 + 28 per-class aggregate cols.
  * Residual stage: C4 ResidualStage (XGB OvR, base_margin=full-train OOF
    logit, 14 binary models, n_estimators=120 matching C3 v2; config recorded).
    Rules: rare precision-audited predicates (support<30) via RuleLayer.
  * Robustness: model seeds {42,43,44}; NESTED lexical control (2-fold
    cross-fitted selection of top-N lexical word/char-bigram features using
    only fold-train OOF residuals; fold models' val probs averaged); 5
    shuffled-semantic placebo seeds; 3 same-support random controls (each
    column independently permuted preserving exact support); B=2000 main
    paired bootstrap (all metrics, incl. mAP CI) + B=5000 fast sensitivity
    (macro/micro/exact/hamming); P3b mAP CI; micro-F1 guardrail.
  * Every choice recorded in SelectionCounter; val thresholds annex policy.

Stages: ``--stage fit`` caches arrays/JSON; ``--stage eval`` runs paired
bootstrap and writes the final result JSON; ``all`` runs both.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CURLIE_SEM_VERSION", "v1.1")

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402
from experiments.campaign2 import curlie_residual_exp as v1  # noqa: E402
from experiments.campaign2 import curlie_semantic as cs  # noqa: E402
from experiments.campaign2.harness import to_jsonable  # noqa: E402

CACHE = ROOT / ".cache" / "campaign2" / "curlie"
C3_V2_JSON = ROOT / "results" / "campaign2" / "curlie_semantic_v2.json"
OUT_DEFAULT = ROOT / "results" / "campaign2" / "curlie_residual_v2.json"
STATE_DIR = ROOT / ".cache" / "campaign2" / "curlie_residual_v2"

# same fixed class-pair interactions as Round-3 v0
SEM_INTERACTIONS = v1.SEM_INTERACTIONS
RES_CFG_BASE = {
    "n_estimators": 120,          # matches C3 v2 (C4 default 200); recorded
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "n_jobs": 8,
    "seed": SEED,
}
ALL_METRICS = list(ev.MULTILABEL_METRICS)
FAST_METRICS = ["macro_f1", "micro_f1"]
FAST4_METRICS = ["macro_f1", "micro_f1", "exact_match", "hamming_accuracy"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    return ch.sha256_file(path)


def _slice_split(split: ch.CurlieSplit, n: int) -> ch.CurlieSplit:
    return ch.CurlieSplit(
        name=split.name, domains=split.domains[:n],
        y=split.y[:n] if split.y is not None else None,
        y_single=split.y_single[:n] if split.y_single is not None else None,
        sha256=split.sha256, sha256_prefix16=split.sha256_prefix16,
    )


# --------------------------------------------------------------------------
# feature blocks
# --------------------------------------------------------------------------
def load_c3_block_a_meta() -> tuple[list[str], list[dict]]:
    """Predicate ids/meta of C3 v2 block A (top-60 a-priori v1.1 predicates)."""
    d = json.loads(C3_V2_JSON.read_text())
    feats = d["blocks"]["A"]["features"]
    ids, meta = [], []
    for f in feats:
        pid = f["gloss"].split("（")[0].strip()
        ids.append(pid)
        meta.append({
            "col": f["col"], "predicate": pid, "target_class": int(f["target_class"]),
            "score_train_oof_gain": float(f["score"]),
            "support_train_reported": int(f["support_train"]),
        })
    return ids, meta


def build_blocks(
    F_tr: pd.DataFrame, F_va: pd.DataFrame,
    sem_cols: list[str], expected_by_col: list[int],
    block_a_ids: list[str], block_a_meta: list[dict],
    configs: list[str],
) -> tuple[dict, dict]:
    """Return (blocks, semantic_meta). Each block: tr/va DataFrames + interactions."""
    H_tr = F_tr.to_numpy(dtype=np.float32)
    H_va = F_va.to_numpy(dtype=np.float32)
    supports = (H_tr > 0).sum(axis=0).astype(np.int64)
    rare_idx = [j for j, s in enumerate(supports) if s < 30]
    tree_idx = [j for j, s in enumerate(supports) if s >= 30]
    rare_cols = [sem_cols[j] for j in rare_idx]

    # ---- A60 (C3 v2 block A) --------------------------------------------
    col_index = {c: j for j, c in enumerate(sem_cols)}
    a_idx = [col_index[p] for p in block_a_ids]
    a_names = [f"A::{k}" for k in range(len(block_a_ids))]
    A_tr = pd.DataFrame(H_tr[:, a_idx], columns=a_names)
    A_va = pd.DataFrame(H_va[:, a_idx], columns=a_names)

    # ---- AGG28 (per-class hit + log1p count over tree predicates) -------
    agg_tr = v1.build_semantic_aggregate(H_tr, tree_idx, expected_by_col)
    agg_va = v1.build_semantic_aggregate(H_va, tree_idx, expected_by_col)

    # ---- HYBRID60 = A first 32 + AGG 28 --------------------------------
    hy_tr = pd.concat([A_tr.iloc[:, :32], agg_tr], axis=1)
    hy_va = pd.concat([A_va.iloc[:, :32], agg_va], axis=1)

    all_blocks = {
        "A60": {
            "tr": A_tr, "va": A_va, "interactions": [],
            "desc": "C3 v2 block A: top-60 a-priori v1.1 predicates by train base-OOF residual gain",
            "provenance": "a_priori_subset (selection mined on train OOF)",
            "meta": block_a_meta,
        },
        "AGG34": {
            "tr": agg_tr, "va": agg_va, "interactions": SEM_INTERACTIONS,
            "desc": "28 per-class aggregate cols (hit + log1p count over tree predicates) + 6 fixed interactions",
            "provenance": "a_priori_aggregate",
            "meta": [{"col": c} for c in agg_tr.columns],
        },
        "HYBRID60": {
            "tr": hy_tr, "va": hy_va, "interactions": [],
            "desc": "top-32 A60 predicates + 28 per-class aggregate cols (60 cols, no interactions)",
            "provenance": "a_priori_subset + a_priori_aggregate",
            "meta": [{"col": c} for c in hy_tr.columns],
        },
    }
    blocks = {k: all_blocks[k] for k in configs}
    sem_meta = {
        "version": cs.VERSION,
        "n_predicates": len(sem_cols),
        "tree_predicates": len(tree_idx),
        "rare_predicates_support_lt_30": rare_cols,
        "rare_support_train": {sem_cols[j]: int(supports[j]) for j in rare_idx},
        "block_a_predicate_ids": block_a_ids,
        "block_a_meta": block_a_meta,
        "supports_min_tree": int(min(int(supports[j]) for j in tree_idx)),
        "rare_idx": rare_idx, "tree_idx": tree_idx,
    }
    return blocks, sem_meta


# --------------------------------------------------------------------------
# residual fitting helpers
# --------------------------------------------------------------------------
def fit_residual(
    name: str, df_tr: pd.DataFrame, df_va: pd.DataFrame, interactions: list,
    y_tr: np.ndarray, oof_logits: np.ndarray, base_val_logits: np.ndarray,
    y_va: np.ndarray, y_single_va: np.ndarray, seed: int = SEED,
    n_estimators: int | None = None,
) -> dict:
    t0 = time.time()
    cfg = {**RES_CFG_BASE, "interaction_pairs": interactions, "seed": int(seed)}
    if n_estimators is not None:
        cfg["n_estimators"] = int(n_estimators)
    stage = ch.ResidualStage(cfg).fit(df_tr, y_tr, oof_logits)
    val_logits, val_prob = stage.predict_components(df_va, base_val_logits)
    th, point = v1.point_and_thresholds(y_va, val_prob, y_single_va)
    dt = round(time.time() - t0, 2)
    log(f"  [{name}] fit+predict {dt}s val macro-F1={point['metrics']['macro_f1']:.5f} "
        f"micro={point['metrics']['micro_f1']:.5f} mAP={point['metrics']['mAP']:.5f}")
    return {
        "val_logits": val_logits, "val_prob": val_prob.astype(np.float64),
        "thresholds": th, "point": point, "fit_s": dt, "audit": stage.audit(),
        "config": cfg,
    }


def select_lexical_features_fold(
    Xtr, names: list[str], y_fold: np.ndarray, oof_prob_fold: np.ndarray,
    n_features: int, per_class_order_seed: int = SEED,
) -> tuple[list[int], list[dict]]:
    """Balanced per-class selection by full MI with residual bins (fold-train only)."""
    residual = y_fold.astype(np.float64) - oof_prob_fold
    XT = Xtr.T.tocsr()
    n = Xtr.shape[0]
    per_class_mi, per_class_order = [], []
    for c in range(ch.N_LABELS):
        bins = v1._residual_bin_ids(residual[:, c])
        mi = v1._mi_feature_vs_bins(XT, bins, n, n_bins=4)
        per_class_mi.append(mi)
        per_class_order.append(np.argsort(-mi))
    selected, seen = [], set()
    selected_meta: list[dict] = []
    pointers = [0] * ch.N_LABELS
    while len(selected) < n_features:
        progressed = False
        for c in range(ch.N_LABELS):
            order = per_class_order[c]
            p = pointers[c]
            while p < order.size and int(order[p]) in seen:
                p += 1
            pointers[c] = p
            if p >= order.size:
                continue
            f = int(order[p])
            pointers[c] = p + 1
            seen.add(f)
            selected.append(f)
            selected_meta.append({
                "feature": names[f], "selected_for_class": c,
                "mi_rank_within_class": int(p),
                "mi": float(per_class_mi[c][f]),
                "train_hit_rate": float(Xtr[:, f].sum() / n),
            })
            progressed = True
            if len(selected) >= n_features:
                break
        if not progressed:
            break
    if len(selected) < n_features:
        raise ValueError(f"only {len(selected)}/{n_features} lexical features available")
    return selected, selected_meta


def nested_lexical_control(
    tr_domains: np.ndarray, y_tr: np.ndarray, oof_logits: np.ndarray,
    va_domains: np.ndarray, base_val_logits: np.ndarray,
    y_va: np.ndarray, y_single_va: np.ndarray,
    n_features: int, *, n_splits: int = 2, seed: int = SEED,
    n_estimators: int | None = None,
) -> dict:
    """2-fold cross-fitted lexical control: selection + fit strictly inside
    each fold-train; val predictions = average of the 2 fold models.

    No val labels and no held-out fold labels are used for lexical feature
    selection; vectorizer vocabulary is also fit inside the fold-train only.
    """
    t0 = time.time()
    strat = np.asarray(y_tr.argmax(axis=1), dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(tr_domains)), strat))
    oof_prob = ch.logit_to_prob(oof_logits)
    val_probs, fold_meta = [], []
    for k, (tr_idx, va_idx) in enumerate(folds):
        t_f = time.time()
        min_df = 20 if len(tr_idx) > 50000 else 5
        w_vec = CountVectorizer(
            analyzer="word", token_pattern=r"[a-z0-9]+", lowercase=True,
            binary=True, min_df=min_df, max_features=2000, dtype=np.float32,
        )
        c_vec = CountVectorizer(
            analyzer="char", ngram_range=(2, 2), lowercase=True,
            binary=True, min_df=min_df, max_features=1000, dtype=np.float32,
        )
        Xw_tr = w_vec.fit_transform(tr_domains[tr_idx])
        Xc_tr = c_vec.fit_transform(tr_domains[tr_idx])
        Xw_va = w_vec.transform(va_domains)
        Xc_va = c_vec.transform(va_domains)
        X_tr = sp.hstack([Xw_tr, Xc_tr], format="csr")
        X_va = sp.hstack([Xw_va, Xc_va], format="csr")
        names = [f"w:{t}" for t in w_vec.get_feature_names_out()] + \
                [f"c:{t}" for t in c_vec.get_feature_names_out()]
        sel, sel_meta = select_lexical_features_fold(
            X_tr, names, y_tr[tr_idx], oof_prob[tr_idx], n_features)
        cols = [m["feature"] for m in sel_meta]
        df_tr = pd.DataFrame(X_tr[:, sel].toarray().astype(np.float32), columns=cols)
        df_va = pd.DataFrame(X_va[:, sel].toarray().astype(np.float32), columns=cols)
        rec = fit_residual(
            f"lexical_fold{k}", df_tr, df_va, [], y_tr[tr_idx], oof_logits[tr_idx],
            base_val_logits, y_va, y_single_va, seed=seed, n_estimators=n_estimators)
        val_probs.append(rec["val_prob"])
        fold_meta.append({
            "fold": k, "n_train": int(len(tr_idx)), "n_val_heldout": int(len(va_idx)),
            "vocab_word": int(Xw_tr.shape[1]), "vocab_char_bigram": int(Xc_tr.shape[1]),
            "stemmer_unique_note": "vectorizer fit on fold-train only",
            "n_features": int(len(sel)), "selected_head": sel_meta[:10],
            "selected_meta": sel_meta,
            "fit_s": rec["fit_s"],
            "fold_total_s": round(time.time() - t_f, 2),
        })
        log(f"    lexical nested fold{k}: vocab={Xw_tr.shape[1]}+{Xc_tr.shape[1]} "
            f"fit={rec['fit_s']}s")
    val_prob = np.mean(np.stack(val_probs, axis=0), axis=0)
    th, point = v1.point_and_thresholds(y_va, val_prob, y_single_va)
    log(f"  [nested_lexical] val macro-F1={point['metrics']['macro_f1']:.5f} "
        f"micro={point['metrics']['micro_f1']:.5f} mAP={point['metrics']['mAP']:.5f} "
        f"({round(time.time() - t0, 1)}s)")
    return {
        "val_prob": val_prob, "thresholds": th, "point": point,
        "folds": fold_meta, "fit_total_s": round(time.time() - t0, 2),
        "n_features": int(n_features),
        "note": "2-fold cross-fitted nested lexical control; val probs average of fold models",
    }


def shuffle_rows(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def permute_columns_same_support(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Independent per-column permutation: exact per-column support preserved."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in df.columns:
        v = df[c].to_numpy()
        out[c] = v[rng.permutation(len(v))]
    return pd.DataFrame(out, columns=list(df.columns))


# --------------------------------------------------------------------------
# fit stage
# --------------------------------------------------------------------------
def run_fit(args) -> dict:
    t_all = time.time()
    state_dir = Path(args.cache_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    ledger_before = ch.ledger_count(ch.LEDGER_PATH)
    log(f"Round4 residual v1 fit; C3 semantic version={cs.VERSION}; test never read")
    tr = ch.load_curlie_split("train", verify=True)
    va = ch.load_curlie_split("validation", verify=True)
    if args.max_train:
        tr = _slice_split(tr, int(args.max_train))
    if args.max_val:
        va = _slice_split(va, int(args.max_val))
    n_tr, n_va = tr.n_rows, va.n_rows
    log(f"loaded train={n_tr} validation={n_va}")

    # ---- base + full-train OOF (C3 v2 cache) -----------------------------
    c2_json = json.loads(ch.C2_BASELINES_JSON.read_text())
    base_rec = c2_json["models"]["B_char_lr"]
    base_th = np.asarray(base_rec["thresholds"], dtype=np.float64)
    base_th_hash = ev.threshold_vector_hash(base_th)
    base_val_prob_full = np.load(CACHE / "val_prob_char_lr.npy").astype(np.float64)
    oof_path = CACHE / "c3_v2_oof_logits.npy"
    val_mine_path = CACHE / "c3_v2_base_val_mine.npy"
    oof_logits_full = np.load(oof_path)
    val_mine_full = np.load(val_mine_path)
    if oof_logits_full.shape != (ch.load_curlie_split("train", verify=False).n_rows, ch.N_LABELS):
        raise ValueError(f"unexpected full OOF shape {oof_logits_full.shape}")
    if base_val_prob_full.shape != (ch.load_curlie_split("validation", verify=False).n_rows, ch.N_LABELS):
        raise ValueError("unexpected val base prob shape")
    align_diff = float(np.max(np.abs(val_mine_full - base_val_prob_full)))
    if align_diff > 1e-6:
        raise ValueError(f"C3 v2 base val probs differ from C2 cache by {align_diff}")
    oof_logits = oof_logits_full[:n_tr] if args.max_train else oof_logits_full
    base_val_prob = base_val_prob_full[:n_va]
    base_val_logits = ch.prob_to_logit(base_val_prob)
    base_point = ev.evaluate_multilabel(
        va.y, base_val_prob, thresholds=base_th, labels=ch.LABEL_NAMES,
        y_single=va.y_single)
    if (not args.max_val) and abs(base_point["metrics"]["macro_f1"] - base_rec["macro_f1"]) > 1e-6:
        raise ValueError("base val macro-F1 mismatch vs C2 JSON")
    log(f"base B_char_lr validated val macro-F1={base_point['metrics']['macro_f1']:.5f}; "
        f"full-train OOF shape={oof_logits.shape} (C3 v2 cache; val diff={align_diff:.2e})")

    # ---- semantic features + blocks -------------------------------------
    sem_cols = list(cs.SEMANTIC_COLUMNS)
    meta_by_id = {m["id"]: m for m in cs.PREDICATE_META}
    expected_by_col = [int(meta_by_id[c]["expected_class"]) for c in sem_cols]
    t0 = time.time()
    F_tr = cs.semantic_features(tr.domains.tolist())[sem_cols]
    F_va = cs.semantic_features(va.domains.tolist())[sem_cols]
    log(f"semantic features computed ({round(time.time() - t0, 1)}s)")
    block_a_ids, block_a_meta = load_c3_block_a_meta()
    configs = [c.strip() for c in str(args.configs).split(",") if c.strip()]
    blocks, sem_meta = build_blocks(
        F_tr, F_va, sem_cols, expected_by_col, block_a_ids, block_a_meta, configs)
    log(f"blocks: " + ", ".join(f"{k}={b['tr'].shape[1]}+{len(b['interactions'])}" for k, b in blocks.items()))

    # ---- fit configs (seed 42) ------------------------------------------
    res_cfg = {**RES_CFG_BASE, "n_estimators": int(args.trees)}
    fitted: dict[str, dict] = {}
    prob_store: dict[str, np.ndarray] = {}
    for cname in configs:
        blk = blocks[cname]
        rec = fit_residual(
            f"{cname}_seed42", blk["tr"], blk["va"], blk["interactions"],
            tr.y, oof_logits, base_val_logits, va.y, va.y_single,
            seed=SEED, n_estimators=int(args.trees))
        fitted[f"{cname}:seed{SEED}"] = rec
        prob_store[f"{cname}_s{SEED}"] = rec["val_prob"].astype(np.float32)
        # reproduce C3 v2 resid_A (same block/config/seed) as sanity check
        if cname == "A60" and not args.max_train and not args.max_val:
            cached_p = CACHE / "c3_v2_prob_resid_A.npy"
            if cached_p.exists():
                cp = np.load(cached_p)
                diff = float(np.max(np.abs(cp - rec["val_prob"])))
                rec["c3_v2_resid_A_cache_max_abs_diff"] = diff
                log(f"  [A60 seed42] vs C3 v2 cached resid_A prob max|diff|={diff:.3e}")

    # ---- select best config by val macro-F1 (annex discovery metric) ----
    best_name = max(
        configs,
        key=lambda c: (fitted[f"{c}:seed{SEED}"]["point"]["metrics"]["macro_f1"],
                       -blocks[c]["tr"].shape[1] - len(blocks[c]["interactions"])))
    best = fitted[f"{best_name}:seed{SEED}"]
    log(f"best config by val macro-F1: {best_name} "
        f"({best['point']['metrics']['macro_f1']:.5f})")

    # ---- multi-seed robustness for best config --------------------------
    seeds = [int(x) for x in str(args.seeds).split(",") if str(x).strip()]
    for s in seeds:
        if s == SEED:
            continue
        rec = fit_residual(
            f"{best_name}_seed{s}", blocks[best_name]["tr"], blocks[best_name]["va"],
            blocks[best_name]["interactions"], tr.y, oof_logits, base_val_logits,
            va.y, va.y_single, seed=s, n_estimators=int(args.trees))
        fitted[f"{best_name}:seed{s}"] = rec
        prob_store[f"{best_name}_s{s}"] = rec["val_prob"].astype(np.float32)

    # ---- nested lexical control -----------------------------------------
    best_n_cols = (blocks[best_name]["tr"].shape[1]
                   + len(blocks[best_name]["interactions"]))
    log(f"nested lexical control: budget={best_n_cols} cols, {args.lex_splits}-fold cross-fitted")
    lex = nested_lexical_control(
        tr.domains, tr.y, oof_logits, va.domains, base_val_logits, va.y, va.y_single,
        n_features=best_n_cols, n_splits=int(args.lex_splits), seed=SEED,
        n_estimators=int(args.trees))
    prob_store["nested_lexical"] = lex["val_prob"].astype(np.float32)

    # ---- placebo: row-shuffled semantic block ---------------------------
    pseeds = [int(x) for x in str(args.placebo_seeds).split(",") if str(x).strip()]
    placebos = {}
    for ps in pseeds:
        tr_sh = shuffle_rows(blocks[best_name]["tr"], ps)
        va_sh = shuffle_rows(blocks[best_name]["va"], ps + 1000)
        rec = fit_residual(
            f"placebo_seed{ps}", tr_sh, va_sh, blocks[best_name]["interactions"],
            tr.y, oof_logits, base_val_logits, va.y, va.y_single,
            seed=SEED, n_estimators=int(args.trees))
        placebos[str(ps)] = {
            "thresholds": [float(x) for x in rec["thresholds"]],
            "thresholds_hash": ev.threshold_vector_hash(rec["thresholds"]),
            "point": rec["point"], "fit_s": rec["fit_s"],
        }
        prob_store[f"placebo_{ps}"] = rec["val_prob"].astype(np.float32)

    # ---- same-support random control (independent column permutation) ---
    rseeds = [int(x) for x in str(args.random_seeds).split(",") if str(x).strip()]
    randoms = {}
    for rs in rseeds:
        tr_r = permute_columns_same_support(blocks[best_name]["tr"], rs)
        va_r = permute_columns_same_support(blocks[best_name]["va"], rs + 2000)
        rec = fit_residual(
            f"random_support_seed{rs}", tr_r, va_r, blocks[best_name]["interactions"],
            tr.y, oof_logits, base_val_logits, va.y, va.y_single,
            seed=SEED, n_estimators=int(args.trees))
        randoms[str(rs)] = {
            "thresholds": [float(x) for x in rec["thresholds"]],
            "thresholds_hash": ev.threshold_vector_hash(rec["thresholds"]),
            "point": rec["point"], "fit_s": rec["fit_s"],
            "support_preserved": "independent per-column permutation (exact train/val support)",
        }
        prob_store[f"random_{rs}"] = rec["val_prob"].astype(np.float32)

    # ---- rare-predicate rule layer (support<30) -------------------------
    rare_cols = sem_meta["rare_predicates_support_lt_30"]
    rule_audit = {"n_rules": 0, "n_accepted": 0, "rules": [],
                  "note": "no rare predicates"}
    rule_prob = best["val_prob"]
    rule_th = best["thresholds"]
    rule_point = best["point"]
    if rare_cols:
        rare_idx = sem_meta["rare_idx"]
        rare_tags_tr = pd.DataFrame(
            F_tr.to_numpy(np.float32)[:, rare_idx], columns=rare_cols)
        rare_tags_va = pd.DataFrame(
            F_va.to_numpy(np.float32)[:, rare_idx], columns=rare_cols)
        specs = [
            ch.RuleSpec(
                rule_id=f"rare::{col}", class_index=int(expected_by_col[j]),
                hit_col=col, direction=1, mode="bias", min_support=1,
                max_support_exclusive=30, min_precision=0.5, min_lift=2.0,
                note="C3 rare predicate routed to rule layer (support<30)")
            for col, j in zip(rare_cols, rare_idx)
        ]
        rl = ch.RuleLayer(specs)
        rule_audit = rl.fit(tr.y, rare_tags_tr)
        rule_logits = rl.apply(best["val_logits"], rare_tags_va)
        rule_prob = ch.logit_to_prob(rule_logits)
        rule_th, rule_point = v1.point_and_thresholds(va.y, rule_prob, va.y_single)
    prob_store["best_rule"] = rule_prob.astype(np.float32)

    # ---- selection counter / state --------------------------------------
    sel = ch.SelectionCounter()
    sel.record("baseline_models_fit", 0, {"note": "reused C2 B_char_lr + C3 v2 full-train OOF cache"})
    sel.record("feature_sets_compared", len(configs) + 2,
               {"configs": configs, "controls": ["nested_lexical", "random_support"]})
    sel.record("configs_compared", len(configs) + 1 + len(pseeds) + len(rseeds) + 1,
               {"note": "configs + nested lexical + placebo seeds + random seeds + rule"})
    sel.record("residual_configs_fit",
               1 + len(configs) + (len(seeds) - 1) + len(pseeds) + len(rseeds),
               {"note": "A60 seed42 included in configs; plus best seeds, placebos, randoms"})
    sel.record("rule_specs_evaluated", len(rare_cols), {"rare_predicates": rare_cols})
    sel.record("semantic_predicate_versions_evaluated", 1, {"version": cs.VERSION})
    sel.record("architecture_versions", 3, {"note": "A60 / AGG34 / HYBRID60 residual configs"})
    sel.record("candidate_rounds", 1, {"note": "Round 4 candidate v1 (after v0)"})

    model_meta = {}
    for key, rec in fitted.items():
        model_meta[key] = {
            "thresholds": [float(x) for x in rec["thresholds"]],
            "thresholds_hash": ev.threshold_vector_hash(rec["thresholds"]),
            "point": rec["point"], "fit_s": rec["fit_s"],
            "config": rec["config"], "audit": rec["audit"],
        }
        if "c3_v2_resid_A_cache_max_abs_diff" in rec:
            model_meta[key]["c3_v2_resid_A_cache_max_abs_diff"] = rec["c3_v2_resid_A_cache_max_abs_diff"]

    state = {
        "schema": "campaign2.curlie.residual_v2.fit",
        "generated_utc": ch.now_utc(),
        "harness_version": ch.HARNESS_VERSION,
        "semantic_version": cs.VERSION,
        "base": {
            "id": "B_char_lr",
            "thresholds": [float(x) for x in base_th],
            "thresholds_hash": base_th_hash,
            "val_point": base_point,
            "val_prob_path": ".cache/campaign2/curlie/val_prob_char_lr.npy",
            "val_prob_sha256": _sha256_file(CACHE / "val_prob_char_lr.npy"),
            "full_train_oof": {
                "path": ".cache/campaign2/curlie/c3_v2_oof_logits.npy",
                "sha256": _sha256_file(oof_path),
                "shape": list(oof_logits_full.shape),
                "recipe": "2-fold OOF of exact C2 B_char_lr recipe (char_wb 2-5 TF-IDF <=50k "
                          "min_df=3 sublinear + OvR LR liblinear C=10 max_iter=300, seed 42), "
                          "full train 566,826",
                "provenance": "reused from C3 v2 cache (generated by C3 via "
                              "curlie_harness.fit_base_oof_logits); val refit max|diff| vs C2 cache",
                "val_refit_max_abs_diff_vs_c2": align_diff,
                "note": "removes Round-3 subset/base-OOF mismatch",
            },
        },
        "configs": {
            cname: {
                "description": blocks[cname]["desc"],
                "provenance": blocks[cname]["provenance"],
                "n_semantic_cols": int(blocks[cname]["tr"].shape[1]),
                "interaction_pairs": [list(x) for x in blocks[cname]["interactions"]],
                "n_input_cols": int(blocks[cname]["tr"].shape[1] + len(blocks[cname]["interactions"])),
                "meta": blocks[cname]["meta"],
            }
            for cname in configs
        },
        "semantic_features": {
            k: v for k, v in sem_meta.items() if k not in ("rare_idx", "tree_idx", "block_a_meta")
        },
        "residual_config": res_cfg,
        "best_config": best_name,
        "best_config_selection_metric": "val macro-F1 @ val-tuned thresholds (annex §2.1)",
        "models": model_meta,
        "multi_seed": {
            "seeds": seeds,
            "keys": {str(s): f"{best_name}:seed{s}" for s in seeds},
        },
        "nested_lexical": {
            "n_features": lex["n_features"],
            "thresholds": [float(x) for x in lex["thresholds"]],
            "thresholds_hash": ev.threshold_vector_hash(lex["thresholds"]),
            "point": lex["point"],
            "folds": lex["folds"], "fit_total_s": lex["fit_total_s"],
            "note": lex["note"],
        },
        "placebo": {"seeds": pseeds, "models": placebos},
        "random_same_support": {"seeds": rseeds, "models": randoms},
        "rule_layer": {"audit": rule_audit,
                       "thresholds": [float(x) for x in rule_th],
                       "thresholds_hash": ev.threshold_vector_hash(rule_th),
                       "point": rule_point,
                       "note": "best config + rare-predicate logit bias (support<30)"},
        "selection_count": sel.to_dict(),
        "discipline": {
            "test_labels_read": False,
            "test_file_never_opened_by_this_script": True,
            "real_ledger_entries_before": int(ledger_before),
            "real_ledger_entries_after": int(ch.ledger_count(ch.LEDGER_PATH)),
            "real_freeze_existed": bool(ch.FREEZE_PATH.exists()),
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
    np.savez(state_dir / "fit_arrays.npz", base_val_prob=base_val_prob.astype(np.float32), **prob_store)
    v1._json_dump(state_dir / "fit_state.json", state)
    log(f"fit stage done in {state['fit_runtime_s']}s -> {state_dir}")
    return state


# --------------------------------------------------------------------------
# eval stage
# --------------------------------------------------------------------------
def paired(y, y_single, prob_a, prob_b, th_a, th_b, metrics, label, B, seed):
    t0 = time.time()
    out = ev.paired_delta_multilabel(
        y, prob_a, prob_b, thresholds_a=th_a, thresholds_b=th_b,
        metrics=metrics, labels=ch.LABEL_NAMES, y_single=y_single, B=int(B), seed=int(seed))
    dt = round(time.time() - t0, 2)
    log(f"  [{label}] B={B} Δmacro-F1={out['delta']['macro_f1']:+.5f} "
        f"[{out['ci_low']['macro_f1']:+.5f},{out['ci_high']['macro_f1']:+.5f}] "
        f"Δmicro={out['delta']['micro_f1']:+.5f} ({dt}s)")
    return out


def summarize_gate(paired_out: dict, **kw) -> dict:
    return {
        "acceptance": ch.judge_acceptance_from_paired(paired_out, **kw),
        "P1_val": ch.judge_p1_from_paired(paired_out, **kw),
    }


def run_eval(args) -> dict:
    t_all = time.time()
    state_dir = Path(args.cache_dir)
    state = json.loads((state_dir / "fit_state.json").read_text())
    arrs = np.load(state_dir / "fit_arrays.npz")
    va = ch.load_curlie_split("validation", verify=True)
    n = va.n_rows
    if args.max_val:
        n = min(int(args.max_val), n)
    y, ys = va.y[:n], va.y_single[:n]
    base_p = arrs["base_val_prob"][:n].astype(np.float64)
    base_th = np.asarray(state["base"]["thresholds"], dtype=np.float64)
    B = int(args.bootstrap)
    B5000 = int(args.bootstrap_5000)
    seed_b = int(args.bootstrap_seed)
    best = state["best_config"]
    log(f"eval: best={best} val n={n} B={B} (fast sensitivity B={B5000}) seed={seed_b}")

    def prob(key):
        return arrs[key][:n].astype(np.float64)

    def th_of_model(key):
        return np.asarray(state["models"][key]["thresholds"], dtype=np.float64)

    comparisons: dict = {}

    # ---- configs vs base (fast) -----------------------------------------
    for cname in state["configs"]:
        key = f"{cname}:seed{SEED}"
        comparisons[f"config::{cname}-B_char_lr"] = paired(
            y, ys, prob(f"{cname}_s{SEED}"), base_p, th_of_model(key), base_th,
            FAST4_METRICS, f"{cname} - B_char_lr", B, seed_b)

    # ---- main candidate: all metrics B=2000 -----------------------------
    best_key = f"{best}:seed{SEED}"
    best_th = th_of_model(best_key)
    main = paired(y, ys, prob(f"{best}_s{SEED}"), base_p, best_th, base_th,
                  ALL_METRICS, f"candidate_v1({best}) - B_char_lr", B, seed_b)
    comparisons["candidate_v1-B_char_lr"] = main
    comparisons["candidate_v1-B_char_lr_B5000_fast"] = paired(
        y, ys, prob(f"{best}_s{SEED}"), base_p, best_th, base_th,
        FAST4_METRICS, "candidate_v1 - B_char_lr (B=5000 fast)", B5000, seed_b)

    # ---- rule layer increment ------------------------------------------
    rule_th = np.asarray(state["rule_layer"]["thresholds"], dtype=np.float64)
    comparisons["candidate_v1+rule-candidate_v1"] = paired(
        y, ys, prob("best_rule"), prob(f"{best}_s{SEED}"), rule_th, best_th,
        FAST_METRICS, "candidate_v1+rule - candidate_v1", B, seed_b)

    # ---- multi-seed robustness -----------------------------------------
    seed_deltas = {}
    for s in state["multi_seed"]["seeds"]:
        key = f"{best}:seed{s}"
        if s == SEED:
            out = {m: {"delta": main["delta"][m], "ci_low": main["ci_low"][m],
                       "ci_high": main["ci_high"][m], "mde80": main["mde80"][m],
                       "p_two_sided": main["p_two_sided"][m]}
                   for m in FAST_METRICS}
        else:
            out_full = paired(
                y, ys, prob(f"{best}_s{s}"), base_p, th_of_model(key), base_th,
                FAST_METRICS, f"candidate_v1 seed{s} - B_char_lr", B, seed_b)
            out = {m: {k: out_full[k][m] for k in ("delta", "ci_low", "ci_high", "mde80", "p_two_sided")}
                   for m in FAST_METRICS}
        seed_deltas[str(s)] = out
    macro_d = [seed_deltas[str(s)]["macro_f1"]["delta"] for s in state["multi_seed"]["seeds"]]
    multi_seed_summary = {
        "seeds": state["multi_seed"]["seeds"],
        "deltas": seed_deltas,
        "n_positive": int(sum(1 for d in macro_d if d > 0)),
        "n_total": len(macro_d),
        "mean_delta_macro_f1": float(np.mean(macro_d)),
        "p4_pass": bool(sum(1 for d in macro_d if d > 0) >= 2 and np.mean(macro_d) > 0),
        "p4_rule": "annex §7 P4: >=2/3 seeds Δ>0 and mean>0",
    }

    # ---- P3b: nested lexical control -----------------------------------
    lex_key = "nested_lexical"
    lex_th = np.asarray(state["nested_lexical"]["thresholds"], dtype=np.float64)
    lex_p = prob(lex_key)
    lex_vs_base = paired(y, ys, lex_p, base_p, lex_th, base_th,
                         FAST4_METRICS, "nested_lexical - B_char_lr", B, seed_b)
    sem_vs_lex = paired(y, ys, prob(f"{best}_s{SEED}"), lex_p, best_th, lex_th,
                        ALL_METRICS, f"semantic({best}) - nested_lexical", B, seed_b)
    sem_vs_lex_b5 = paired(y, ys, prob(f"{best}_s{SEED}"), lex_p, best_th, lex_th,
                           FAST_METRICS, "semantic - nested_lexical (B=5000 fast)", B5000, seed_b)
    comparisons["nested_lexical-B_char_lr"] = lex_vs_base
    comparisons["P3b_semantic-nested_lexical"] = sem_vs_lex
    comparisons["P3b_semantic-nested_lexical_B5000_fast"] = sem_vs_lex_b5

    # ---- placebo seeds -------------------------------------------------
    placebo_res = {}
    pvals = []
    for ps in state["placebo"]["seeds"]:
        p_th = np.asarray(state["placebo"]["models"][str(ps)]["thresholds"], dtype=np.float64)
        o = paired(y, ys, prob(f"placebo_{ps}"), base_p, p_th, base_th,
                   FAST_METRICS, f"placebo seed{ps} - B_char_lr", B, seed_b)
        comparisons[f"placebo_{ps}-B_char_lr"] = o
        placebo_res[str(ps)] = {
            "delta_macro_f1": o["delta"]["macro_f1"],
            "ci_low": o["ci_low"]["macro_f1"], "ci_high": o["ci_high"]["macro_f1"],
            "significantly_positive": bool(o["ci_low"]["macro_f1"] > 0),
            "le_zero": bool(o["delta"]["macro_f1"] <= 0),
        }
        pvals.append(o["delta"]["macro_f1"])
    placebo_summary = {
        "seeds": state["placebo"]["seeds"],
        "per_seed": placebo_res,
        "mean_delta_macro_f1": float(np.mean(pvals)),
        "n_positive": int(sum(1 for v in pvals if v > 0)),
        "n_significantly_positive": int(sum(1 for r in placebo_res.values() if r["significantly_positive"])),
        "no_significant_positive": bool(all(not r["significantly_positive"] for r in placebo_res.values())),
        "all_le_zero": bool(all(r["le_zero"] for r in placebo_res.values())),
    }

    # ---- same-support random controls ----------------------------------
    random_res = {}
    for rs in state["random_same_support"]["seeds"]:
        r_th = np.asarray(state["random_same_support"]["models"][str(rs)]["thresholds"], dtype=np.float64)
        o = paired(y, ys, prob(f"random_{rs}"), base_p, r_th, base_th,
                   FAST_METRICS, f"random_support seed{rs} - B_char_lr", B, seed_b)
        o2 = paired(y, ys, prob(f"{best}_s{SEED}"), prob(f"random_{rs}"),
                    best_th, r_th, FAST_METRICS,
                    f"semantic - random_support seed{rs}", B, seed_b)
        comparisons[f"random_support_{rs}-B_char_lr"] = o
        comparisons[f"semantic-random_support_{rs}"] = o2
        random_res[str(rs)] = {
            "vs_base_delta_macro_f1": o["delta"]["macro_f1"],
            "vs_base_ci_low": o["ci_low"]["macro_f1"],
            "vs_base_ci_high": o["ci_high"]["macro_f1"],
            "semantic_minus_random_delta": o2["delta"]["macro_f1"],
            "semantic_minus_random_ci_low": o2["ci_low"]["macro_f1"],
            "semantic_minus_random_ci_high": o2["ci_high"]["macro_f1"],
        }
    p3c_full = {
        "placebo": placebo_summary,
        "random_same_support": random_res,
        "note": "placebo = row-shuffled semantic block; random_same_support = independent "
                "per-column permutation preserving exact column support",
    }

    # ---- gates & tier ---------------------------------------------------
    gates = {
        "P3a_ablation_candidate_vs_base": summarize_gate(main),
        "P3b_semantic_vs_nested_lexical": summarize_gate(sem_vs_lex),
        "P3c_placebo_and_random": p3c_full,
        "P4_multi_seed": multi_seed_summary,
        "note": "VAL discovery gates only; test is pristine and unread. Candidate/control "
                "thresholds selected on val (annex discovery policy), so val deltas are optimistic.",
    }
    delta_resid = main["delta"]["macro_f1"]
    ci_resid = main["ci_low"]["macro_f1"]
    delta_sem_lex = sem_vs_lex["delta"]["macro_f1"]
    ci_sem_lex = sem_vs_lex["ci_low"]["macro_f1"]
    placebo_not_pos = placebo_summary["no_significant_positive"]
    if (delta_resid >= 0.005 and ci_resid > 0 and ci_sem_lex > 0 and placebo_not_pos):
        t1_branch = "CONTINUE-CURLIE"
    elif (delta_resid > 0 and ci_resid > 0 and ci_sem_lex <= 0):
        t1_branch = "UPGRADE-ONLY"
    elif (delta_resid < 0.005 or ci_resid <= 0) and ci_sem_lex <= 0:
        t1_branch = "PIVOT"
    else:
        t1_branch = "OTHER (see deltas; e.g. delta>=0.005 but sem-lex CI<=0 or placebo positive)"
    candidate_gate = {
        "P1_val_passed": gates["P3a_ablation_candidate_vs_base"]["P1_val"]["passed"],
        "acceptance_passed": gates["P3a_ablation_candidate_vs_base"]["acceptance"]["passed"],
        "min_meaningful_effect": 0.01,
        "delta_macro_f1": delta_resid,
        "ci_low": ci_resid,
        "ci_high": main["ci_high"]["macro_f1"],
        "mde80": main["mde80"]["macro_f1"],
        "relative_gain": delta_resid / state["base"]["val_point"]["metrics"]["macro_f1"],
        "P3b_minus_lexical_delta": delta_sem_lex,
        "P3b_minus_lexical_ci_low": ci_sem_lex,
        "T1_provisional_branch": t1_branch,
        "tier": ("discovery-positive-below-min-effect (suggestive; no run-through claim)"
                 if delta_resid > 0 and ci_resid > 0 and delta_resid < 0.01
                 else ("run-through-candidate (needs confirmation)" if delta_resid >= 0.01 and ci_resid > 0
                       else "null/negative")),
        "note": "P1 requires Δ≥max(0.01, MDE80)+CI>0 at pristine test; this is VAL discovery only.",
    }

    # ---- per-class main (point + CI) -----------------------------------
    pc = {
        "base_f1": state["base"]["val_point"]["per_class_f1"],
        "candidate_f1": state["models"][best_key]["point"]["per_class_f1"],
        "delta": main["per_class_f1_delta"],
        "ci_low": main["per_class_f1_ci_low"],
        "ci_high": main["per_class_f1_ci_high"],
        "losses_sorted": [{"class": k, "delta": float(v)} for k, v in
                          sorted(main["per_class_f1_delta"].items(), key=lambda kv: kv[1]) if v < 0],
        "gains_sorted": [{"class": k, "delta": float(v)} for k, v in
                         sorted(main["per_class_f1_delta"].items(), key=lambda kv: -kv[1]) if v > 0],
    }

    result = {
        "schema": "campaign2.curlie.residual_v2",
        "generated_utc": ch.now_utc(),
        "harness_version": ch.HARNESS_VERSION,
        "protocol": "Phase 2 Round 4: full-train base OOF, 3 configs, nested lexical control, "
                    "3-seed robustness, 5 placebo seeds, 3 same-support random controls; "
                    "train->val discovery, test labels never read.",
        "base": state["base"],
        "configs": state["configs"],
        "semantic_features": state["semantic_features"],
        "residual_config": state["residual_config"],
        "best_config": best,
        "best_config_selection_metric": state["best_config_selection_metric"],
        "models": state["models"],
        "nested_lexical": state["nested_lexical"],
        "placebo": state["placebo"],
        "random_same_support": state["random_same_support"],
        "rule_layer": state["rule_layer"],
        "comparisons": comparisons,
        "gates": gates,
        "multi_seed": multi_seed_summary,
        "candidate_gate": candidate_gate,
        "per_class": pc,
        "selection_count": state["selection_count"],
        "discipline": state["discipline"] | {
            "real_ledger_entries_after_eval": int(ch.ledger_count(ch.LEDGER_PATH)),
            "val_rows_evaluated": int(n),
        },
        "bootstrap": {"B_main": B, "B_fast_sensitivity": B5000, "seed": seed_b,
                      "shared_resamples": True, "unit": "row (domain, entity-disjoint)"},
        "versions": state["versions"],
        "fit_runtime_s": state["fit_runtime_s"],
        "eval_runtime_s": round(time.time() - t_all, 2),
    }
    v1._json_dump(Path(args.out), result)
    log(f"eval stage done in {result['eval_runtime_s']}s -> {args.out}")
    return result


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "eval", "all"], default="all")
    ap.add_argument("--configs", default="A60,AGG34,HYBRID60")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--placebo-seeds", default="42,43,44,45,46")
    ap.add_argument("--random-seeds", default="42,43,44")
    ap.add_argument("--lex-splits", type=int, default=2)
    ap.add_argument("--trees", type=int, default=RES_CFG_BASE["n_estimators"])
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-5000", type=int, default=5000)
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--cache-dir", default=str(STATE_DIR))
    ap.add_argument("--max-train", type=int, default=None, help="debug only")
    ap.add_argument("--max-val", type=int, default=None, help="debug only")
    args = ap.parse_args(argv)
    out = None
    if args.stage in ("fit", "all"):
        out = run_fit(args)
    if args.stage in ("eval", "all"):
        out = run_eval(args)
    return out


if __name__ == "__main__":
    main()
