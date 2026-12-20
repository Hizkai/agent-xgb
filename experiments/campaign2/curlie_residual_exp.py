"""Phase 2 Round 3 — Curlie residual-stage candidate v0 + three controls (C4).

Discovery only: train (subset) -> validation; **test is never read**.

Pipeline
  base            : C2 frozen strongest classic `B_char_lr`
                    (char_wb 2-5 TF-IDF <=50k + OvR LR C=10; val probs/thresholds
                    from C2 results + `.cache/campaign2/curlie/val_prob_char_lr.npy`).
  base_margin     : logit(base_oof) on a deterministic stratified train subset
                    (inner 2-fold OOF re-fitting the exact B_char_lr recipe);
                    val uses logit(C2 full-train base val prob).
  semantic block  : C3 `curlie_semantic` predicates (version via
                    `CURLIE_SEM_VERSION`, default v1.1): rare tags (train
                    support < 30) are routed to RuleLayer; remaining predicates
                    are aggregated per expected class into 2 columns
                    (hit_any, log1p(predicate_hit_count)) = 28 cols, plus 6 fixed
                    class-pair interactions = 34 input columns (<=60 budget).
  residual stage  : `curlie_harness.ResidualStage` (XGB per class with
                    base_margin=logit(base_oof); only semantic cols+interactions).
  rule layer      : `curlie_harness.RuleLayer` for rare precise C3 predicates
                    (logit bias, audited support/precision/lift).
  thresholds      : annex policy (per class max F1 on val, grid 0.05..0.95,
                    tie -> smallest); candidate/control thresholds selected on
                    val (discovery; test not touched).
  controls        : P3(a) ablation = base (no semantic residual) vs candidate;
                    P3(b) lexical control = same 34-column budget, top lexical
                    word/char-bigram features selected by MI with base residual
                    bins on train OOF residuals (train only);
                    P3(c) placebo = row-shuffled semantic block (train/val
                    independently) residual stage.

Stages: ``--stage fit`` computes features/models/points and caches arrays+JSON
under ``--cache-dir``; ``--stage eval`` runs the paired bootstrap (B=2000,
seed 20261220, shared resamples) and writes the final result JSON; ``all`` runs
both.

Run:
  uv run python -m experiments.campaign2.curlie_residual_exp --stage all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# C3 predicate version must be chosen before importing curlie_semantic
if "--sem-version" in sys.argv:
    os.environ["CURLIE_SEM_VERSION"] = sys.argv[sys.argv.index("--sem-version") + 1]
else:
    os.environ.setdefault("CURLIE_SEM_VERSION", "v1.1")

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import curlie_baselines as c2b  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402
from experiments.campaign2 import curlie_semantic as cs  # noqa: E402
from experiments.campaign2.harness import to_jsonable  # noqa: E402

CACHE = ROOT / ".cache" / "campaign2" / "curlie"
OUT_DEFAULT = ROOT / "results" / "campaign2" / "curlie_residual_v1.json"
STATE_DIR = ROOT / ".cache" / "campaign2" / "curlie_residual_v1"

SEM_INTERACTIONS = [
    ("sem_c01_hit", "sem_c12_hit"),  # Business x Society
    ("sem_c02_hit", "sem_c10_hit"),  # Computers x Science
    ("sem_c00_hit", "sem_c12_hit"),  # Arts x Society
    ("sem_c08_hit", "sem_c13_hit"),  # Recreation x Sports
    ("sem_c05_hit", "sem_c12_hit"),  # Home x Society
    ("sem_c11_hit", "sem_c01_hit"),  # Shopping x Business
]

RESIDUAL_CFG = {
    "n_estimators": 200,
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


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    return ch.sha256_file(path)


def _json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False))
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# train subset + base OOF
# --------------------------------------------------------------------------
def stratified_train_subset(y_single: np.ndarray, n_total: int, seed: int = SEED) -> np.ndarray:
    """Deterministic proportional stratified sample of train rows by primary label."""
    y = np.asarray(y_single)
    n = y.size
    if n_total > n:
        raise ValueError("n_total exceeds train size")
    classes = np.arange(ch.N_LABELS)
    counts = np.array([int((y == c).sum()) for c in classes], dtype=np.float64)
    raw = counts * n_total / n
    alloc = np.floor(raw).astype(int)
    alloc = np.minimum(alloc, counts.astype(int))
    rem = int(n_total - alloc.sum())
    if rem > 0:
        order = np.argsort(-(raw - alloc))
        for c in order:
            if rem <= 0:
                break
            if alloc[c] < counts[c]:
                alloc[c] += 1
                rem -= 1
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(ch.N_LABELS):
        ids = np.where(y == c)[0]
        if alloc[c] > 0:
            parts.append(rng.choice(ids, size=int(alloc[c]), replace=False))
    idx = np.sort(np.concatenate(parts).astype(np.int64))
    return idx


def _base_char_lr_fit_predict(domains_tr, y_tr, domains_ev):
    """Exact C2 B_char_lr recipe (char TF-IDF 2-5 <=50k + OvR LR C=10)."""
    vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), max_features=50000,
        min_df=3, sublinear_tf=True,
    )
    Xtr = vec.fit_transform(domains_tr)
    Xev = vec.transform(domains_ev)
    clf = c2b.fit_ovr_lr(Xtr, y_tr, C=10.0, max_iter=300)
    return np.asarray(clf.predict_proba(Xev), dtype=np.float64)


# --------------------------------------------------------------------------
# semantic block from C3 predicates
# --------------------------------------------------------------------------
def build_semantic_aggregate(
    H: np.ndarray, tree_idx: list[int], meta_by_col: list[int],
) -> pd.DataFrame:
    """Per expected class: hit_any (binary) + log1p(count) weight = 2 cols/class."""
    cols: dict[str, np.ndarray] = {}
    n = H.shape[0]
    for c in range(ch.N_LABELS):
        idx = [j for j in tree_idx if meta_by_col[j] == c]
        if idx:
            sub = H[:, idx]
            hit = (sub > 0).any(axis=1).astype(np.float32)
            weight = np.log1p(sub.sum(axis=1)).astype(np.float32)
        else:
            hit = np.zeros(n, dtype=np.float32)
            weight = np.zeros(n, dtype=np.float32)
        cols[f"sem_c{c:02d}_hit"] = hit
        cols[f"sem_c{c:02d}_weight"] = weight
    return pd.DataFrame(cols)


# --------------------------------------------------------------------------
# lexical control: same budget, top word/char-bigram features by MI with
# base residual bins (train OOF only)
# --------------------------------------------------------------------------
def _residual_bin_ids(residual: np.ndarray) -> np.ndarray:
    """Map continuous residual r = y - p_base into 4 fixed bins."""
    return np.digitize(residual, bins=[-0.5, 0.0, 0.5])  # 0..3


def _mi_feature_vs_bins(XT, bin_ids: np.ndarray, n_rows: int, n_bins: int = 4) -> np.ndarray:
    """Full mutual information between binary feature (1/0) and residual bin."""
    n = float(n_rows)
    B = np.zeros((int(n_rows), n_bins), dtype=np.float32)
    B[np.arange(int(n_rows)), bin_ids.astype(int)] = 1.0
    counts = XT @ B  # F x n_bins: feature=1 & bin counts
    if sp.issparse(counts):
        counts = counts.toarray()
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim == 1:
        counts = counts.reshape(-1, n_bins)
    total_f = counts.sum(axis=1)
    # bin totals over rows (independent of features; NOT counts.sum(axis=0))
    total_b = np.bincount(bin_ids.astype(int), minlength=n_bins).astype(np.float64)
    p1 = total_f / n
    p0 = 1.0 - p1
    pb = total_b / n
    p1b = counts / n
    p0b = (total_b[None, :] - counts) / n
    eps = 1e-12
    denom1 = p1[:, None] * pb[None, :] + eps
    denom0 = p0[:, None] * pb[None, :] + eps
    with np.errstate(divide="ignore", invalid="ignore"):
        term1 = np.where(p1b > 0, p1b * np.log(p1b / denom1), 0.0)
        term0 = np.where((p0b > 0) & (p0[:, None] > 0), p0b * np.log(p0b / denom0), 0.0)
    return (term1 + term0).sum(axis=1)


def build_lexical_control(
    train_domains: np.ndarray,
    y_train: np.ndarray,
    base_oof_prob: np.ndarray,
    val_domains: np.ndarray,
    n_features: int = 34,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Same-budget lexical residual block (word tokens + char bigrams)."""
    n = len(train_domains)
    t0 = time.time()
    w_vec = CountVectorizer(
        analyzer="word", token_pattern=r"[a-z0-9]+", lowercase=True, binary=True,
        min_df=20, max_features=2000, dtype=np.float32,
    )
    c_vec = CountVectorizer(
        analyzer="char", ngram_range=(2, 2), lowercase=True, binary=True,
        min_df=20, max_features=1000, dtype=np.float32,
    )
    Xw_tr = w_vec.fit_transform(train_domains)
    Xw_va = w_vec.transform(val_domains)
    Xc_tr = c_vec.fit_transform(train_domains)
    Xc_va = c_vec.transform(val_domains)
    Xtr = sp.hstack([Xw_tr, Xc_tr], format="csr")
    Xva = sp.hstack([Xw_va, Xc_va], format="csr")
    names = [f"w:{t}" for t in w_vec.get_feature_names_out()] + \
            [f"c:{t}" for t in c_vec.get_feature_names_out()]
    XT = Xtr.T.tocsr()
    residual = y_train.astype(np.float64) - base_oof_prob
    per_class_mi = []
    per_class_order = []
    for c in range(ch.N_LABELS):
        bins = _residual_bin_ids(residual[:, c])
        mi = _mi_feature_vs_bins(XT, bins, n, n_bins=4)
        per_class_mi.append(mi)
        per_class_order.append(np.argsort(-mi))
    selected: list[int] = []
    selected_meta: list[dict] = []
    seen: set[int] = set()
    pointers = [0] * ch.N_LABELS
    F = Xtr.shape[1]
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
                "feature": names[f],
                "selected_for_class": c,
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
        raise ValueError(f"only {len(selected)} lexical features available")
    # unique column names (features are unique)
    col_names = [m["feature"] for m in selected_meta]
    lex_tr = pd.DataFrame(Xtr[:, selected].toarray().astype(np.float32), columns=col_names)
    lex_va = pd.DataFrame(Xva[:, selected].toarray().astype(np.float32), columns=col_names)
    meta = {
        "n_features": int(len(selected)),
        "vocab_word": int(Xw_tr.shape[1]),
        "vocab_char_bigram": int(Xc_tr.shape[1]),
        "selected": selected_meta,
        "selection_data": "train subset + fold-local base OOF residuals (no val labels)",
        "residual_bins": "r = y - p_base_oof; bins at [-0.5, 0.0, 0.5] (4 bins)",
        "note": "same 34-column budget as semantic block (28 hit/weight + 6 interactions); "
                "no interactions in lexical block",
        "build_s": round(time.time() - t0, 2),
    }
    return lex_tr, lex_va, meta


# --------------------------------------------------------------------------
# shared evaluation helpers
# --------------------------------------------------------------------------
def point_and_thresholds(y, prob, y_single) -> tuple[np.ndarray, dict]:
    th = ev.select_thresholds_multilabel(y, prob)
    point = ev.evaluate_multilabel(
        y, prob, thresholds=th, labels=ch.LABEL_NAMES, y_single=y_single)
    return th, point


def _model_block(th, point, **extra) -> dict:
    out = {
        "thresholds": [float(x) for x in th],
        "thresholds_hash": ev.threshold_vector_hash(th),
        "point": point,
    }
    out.update(extra)
    return out


# --------------------------------------------------------------------------
# fit stage
# --------------------------------------------------------------------------
def run_fit(args) -> dict:
    t_all = time.time()
    state_dir = Path(args.cache_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    log(f"C3 semantic version={cs.VERSION} predicates={len(cs.PREDICATE_META)}; "
        f"test will never be read")
    ledger_before = ch.ledger_count(ch.LEDGER_PATH)
    real_freeze_before = ch.FREEZE_PATH.exists()

    tr = ch.load_curlie_split("train", verify=True)
    va = ch.load_curlie_split("validation", verify=True)
    log(f"loaded train={tr.n_rows} validation={va.n_rows}")

    # ---- C2 frozen strongest baseline B_char_lr -------------------------
    c2_json = json.loads(ch.C2_BASELINES_JSON.read_text())
    base_id = c2_json["strongest_classic_baseline"]["name"]
    if base_id != "B_char_lr":
        raise ValueError(f"C2 strongest baseline is {base_id!r}, expected B_char_lr")
    base_rec = c2_json["models"]["B_char_lr"]
    base_th = np.asarray(base_rec["thresholds"], dtype=np.float64)
    base_th_hash = ev.threshold_vector_hash(base_th)
    if base_th_hash != ev.threshold_vector_hash(base_rec["thresholds"]):
        raise ValueError("base threshold hash mismatch")
    base_val_prob = np.load(CACHE / "val_prob_char_lr.npy").astype(np.float64)
    if base_val_prob.shape != va.y.shape:
        raise ValueError(f"cached val prob shape {base_val_prob.shape} != {va.y.shape}")
    base_val_prob_sha = hashlib.sha256((CACHE / "val_prob_char_lr.npy").read_bytes()).hexdigest()
    base_point = ev.evaluate_multilabel(
        va.y, base_val_prob, thresholds=base_th, labels=ch.LABEL_NAMES,
        y_single=va.y_single)
    if abs(base_point["metrics"]["macro_f1"] - base_rec["macro_f1"]) > 1e-6:
        raise ValueError("base val macro-F1 does not match C2 JSON")
    base_val_logits = ch.prob_to_logit(base_val_prob)
    log(f"base B_char_lr validated: val macro-F1={base_point['metrics']['macro_f1']:.4f} "
        f"mAP={base_point['metrics']['mAP']:.4f} thresholds_hash={base_th_hash[:12]}")

    # ---- train subset + base OOF logits (inner 2-fold, exact recipe) ----
    idx = stratified_train_subset(tr.y_single if tr.y_single is not None else tr.y.argmax(1),
                                  args.n_train_subset, seed=SEED)
    dom_sub = tr.domains[idx]
    y_sub = tr.y[idx]
    idx_hash = hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()[:16]
    subset_counts = {ch.LABEL_NAMES[c]: int((tr.y[idx, c] == 1).sum()) for c in range(ch.N_LABELS)}
    log(f"train subset n={len(idx)} (seed=42, idx_sha256[:16]={idx_hash}); "
        f"rare-class counts={subset_counts['Kids and Teens']}/{subset_counts['News']}")
    t0 = time.time()
    base_oof_logits, base_folds = ch.fit_base_oof_logits(
        dom_sub, y_sub, _base_char_lr_fit_predict, n_splits=2, seed=SEED)
    base_oof_prob = ch.logit_to_prob(base_oof_logits)
    base_oof_s = round(time.time() - t0, 2)
    log(f"base OOF logits done ({base_oof_s}s): folds={base_folds}")

    # ---- C3 semantic predicate matrix on full train (support partition) --
    t0 = time.time()
    sem_cols = list(cs.SEMANTIC_COLUMNS)
    meta_by_id = {m["id"]: m for m in cs.PREDICATE_META}
    expected_by_col = [int(meta_by_id[c]["expected_class"]) for c in sem_cols]
    F_full = cs.semantic_features(tr.domains.tolist())
    H_full = F_full[sem_cols].to_numpy(dtype=np.float32)
    del F_full
    supports = (H_full > 0).sum(axis=0).astype(np.int64)
    rare_idx = [j for j, s in enumerate(supports) if s < 30]
    tree_idx = [j for j, s in enumerate(supports) if s >= 30]
    rare_cols = [sem_cols[j] for j in rare_idx]
    F_val = cs.semantic_features(va.domains.tolist())
    H_val = F_val[sem_cols].to_numpy(dtype=np.float32)
    del F_val
    H_sub = H_full[idx]
    # rule layer on full train (rare precise predicates)
    rare_tags_tr = pd.DataFrame(H_full[:, rare_idx], columns=rare_cols) if rare_idx else pd.DataFrame(index=np.arange(tr.n_rows))
    rare_tags_va = pd.DataFrame(H_val[:, rare_idx], columns=rare_cols) if rare_idx else pd.DataFrame(index=np.arange(va.n_rows))
    sem_support_summary = {
        "n_predicates": len(sem_cols),
        "tree_predicates": len(tree_idx),
        "rare_predicates_support_lt_30": len(rare_idx),
        "rare": [
            {"id": sem_cols[j], "support_train": int(supports[j]),
             "expected_class": int(expected_by_col[j]),
             "kind": meta_by_id[sem_cols[j]].get("kind"),
             "provenance": meta_by_id[sem_cols[j]].get("provenance")}
            for j in rare_idx
        ],
        "support_min_tree": int(min(supports[j] for j in tree_idx)) if tree_idx else None,
        "semantic_features_s": round(time.time() - t0, 2),
    }
    log(f"semantic matrix: {len(sem_cols)} predicates -> tree={len(tree_idx)}, "
        f"rare(<30)={len(rare_idx)} ({[ (sem_cols[j], int(supports[j])) for j in rare_idx ]})")
    del H_full

    sem_tr = build_semantic_aggregate(H_sub, tree_idx, expected_by_col)
    sem_va = build_semantic_aggregate(H_val, tree_idx, expected_by_col)
    if sem_tr.shape[1] > 60:
        raise ch.BudgetError("semantic block exceeds 60 columns")
    log(f"semantic aggregate block {sem_tr.shape[1]} cols + {len(SEM_INTERACTIONS)} interactions")

    # ---- residual stages ------------------------------------------------
    def _fit_stage(name: str, sem_train_df: pd.DataFrame, sem_val_df: pd.DataFrame,
                   interactions: list[tuple[str, str]]):
        t_st = time.time()
        cfg = {**RESIDUAL_CFG, "interaction_pairs": interactions}
        stage = ch.ResidualStage(cfg).fit(sem_train_df, y_sub, base_oof_logits)
        val_logits, val_prob = stage.predict_components(sem_val_df, base_val_logits)
        th, point = point_and_thresholds(va.y, val_prob, va.y_single)
        dt = round(time.time() - t_st, 2)
        log(f"  [{name}] fit+predict {dt}s val macro-F1={point['metrics']['macro_f1']:.4f} "
            f"mAP={point['metrics']['mAP']:.4f}")
        return {
            "stage": stage, "val_logits": val_logits, "val_prob": val_prob,
            "thresholds": th, "point": point, "fit_s": dt, "audit": stage.audit(),
        }

    log("fitting residual stages ...")
    sem_res = _fit_stage("semantic_residual", sem_tr, sem_va, SEM_INTERACTIONS)

    # lexical control (same 34-column budget)
    lex_tr, lex_va, lex_meta = build_lexical_control(
        dom_sub, y_sub, base_oof_prob, va.domains,
        n_features=len(sem_tr.columns) + len(SEM_INTERACTIONS), seed=SEED)
    lex_res = _fit_stage("lexical_control", lex_tr, lex_va, [])

    # placebo: row-shuffled semantic block (train/val independently)
    placebo_seeds = [int(x) for x in str(args.placebo_seeds).split(",") if str(x).strip()]
    placebo_res = {}
    for pseed in placebo_seeds:
        rng = np.random.default_rng(pseed)
        sem_tr_sh = sem_tr.iloc[rng.permutation(len(sem_tr))].reset_index(drop=True)
        sem_va_sh = sem_va.iloc[rng.permutation(len(sem_va))].reset_index(drop=True)
        placebo_res[pseed] = _fit_stage(f"placebo_shuffled_seed{pseed}", sem_tr_sh, sem_va_sh,
                                        SEM_INTERACTIONS)

    # ---- rule layer for rare precise C3 predicates -----------------------
    rule_specs = [
        ch.RuleSpec(
            rule_id=f"rare::{col}", class_index=int(expected_by_col[j]),
            hit_col=col, direction=1, mode="bias", min_support=1,
            max_support_exclusive=30, min_precision=0.5, min_lift=2.0,
            note="C3 rare predicate routed to rule layer (support<30)",
        )
        for col, j in zip(rare_cols, rare_idx)
    ]
    rule_layer = ch.RuleLayer(rule_specs)
    rule_audit = rule_layer.fit(tr.y, rare_tags_tr) if rule_specs else {
        "n_rules": 0, "n_accepted": 0, "rules": [], "note": "no rare predicates",
        "rule_layer_hash": ch.sha256_canonical([]),
    }
    if rule_specs:
        cand_full_logits = rule_layer.apply(sem_res["val_logits"], rare_tags_va)
        cand_full_prob = ch.logit_to_prob(cand_full_logits)
    else:
        cand_full_logits = sem_res["val_logits"]
        cand_full_prob = sem_res["val_prob"]
    cand_full_th, cand_full_point = point_and_thresholds(va.y, cand_full_prob, va.y_single)
    log(f"rule layer: rules={rule_audit['n_rules']} accepted={rule_audit['n_accepted']} "
        f"-> candidate_v0(val) macro-F1={cand_full_point['metrics']['macro_f1']:.4f}")

    # ---- selection counter / state --------------------------------------
    sel = ch.SelectionCounter()
    sel.record("baseline_models_fit", 0, {"note": "reused C2 B_char_lr; base OOF refit 2 inner folds on train subset"})
    sel.record("feature_sets_compared", 3, {"sets": ["semantic_aggregate", "lexical_control", "placebo_shuffled"]})
    sel.record("configs_compared", 1 + 1 + len(placebo_seeds) + 1, {"note": "base reused + residual/lexical/placebo/rule"})
    sel.record("residual_configs_fit", 1 + 1 + len(placebo_seeds), {"note": "semantic, lexical, placebo seeds"})
    sel.record("rule_specs_evaluated", len(rule_specs), {"rare_predicates": rare_cols})
    sel.record("candidate_rounds", 0, {"note": "Round 3 candidate v0 (first residual round)"})
    sel.record("architecture_versions", 1, {"note": "residual v0: 28 semantic agg + 6 interactions + rule layer"})
    sel.record("semantic_predicate_versions_evaluated", 1, {"version": cs.VERSION})

    state = {
        "schema": "campaign2.curlie.residual_v1.fit",
        "generated_utc": ch.now_utc(),
        "harness_version": ch.HARNESS_VERSION,
        "semantic_version": cs.VERSION,
        "base": {
            "id": base_id,
            "recipe": "char_wb TF-IDF 2-5 max_features=50000 min_df=3 sublinear_tf + "
                      "OvR LogisticRegression C=10 liblinear max_iter=300 seed=42",
            "source_json": str(ch.C2_BASELINES_JSON.relative_to(ROOT)),
            "val_prob_path": str((CACHE / "val_prob_char_lr.npy").relative_to(ROOT)),
            "val_prob_sha256": base_val_prob_sha,
            "thresholds": [float(x) for x in base_th],
            "thresholds_hash": base_th_hash,
            "val_point": base_point,
            "c2_reported_macro_f1": base_rec["macro_f1"],
            "train_oof": {
                "n_train_subset": int(len(idx)),
                "subset_seed": SEED,
                "subset_indices_sha256_16": idx_hash,
                "subset_class_counts": subset_counts,
                "n_splits": 2,
                "folds": base_folds,
                "base_oof_fit_s": base_oof_s,
                "base_margin": "logit(clip(p,1e-6,1-1e-6)) fold-local base OOF on train subset",
                "caveat": "base OOF folds train base on ~75k rows (subset/2), while val uses "
                          "C2 full-train base probs (566k) — base_margin calibration/strength "
                          "differs between train and val; disclosed",
            },
        },
        "train_subset": {
            "n": int(len(idx)),
            "of_total": int(tr.n_rows),
            "seed": SEED,
            "indices_sha256_16": idx_hash,
            "class_counts": subset_counts,
            "strategy": "deterministic proportional stratified by primary label (y_single)",
        },
        "semantic": {
            "module": "experiments/campaign2/curlie_semantic.py",
            "version": cs.VERSION,
            "selection_bias_note": "C3 v1.1 predicates were grown after inspecting train errors "
                                   "(C3 disclosed); candidate v0 adopts v1.1, not a clean a-priori set",
            "n_predicates": len(sem_cols),
            "supports": sem_support_summary,
            "tree_predicates": [sem_cols[j] for j in tree_idx],
            "rare_predicates": rare_cols,
            "aggregate_columns": list(sem_tr.columns),
            "n_aggregate_columns": int(sem_tr.shape[1]),
            "interaction_pairs": [list(p) for p in SEM_INTERACTIONS],
            "n_interactions": len(SEM_INTERACTIONS),
            "total_input_columns": int(sem_tr.shape[1] + len(SEM_INTERACTIONS)),
            "rule": "rare predicates (support<30) excluded from tree block -> RuleLayer",
        },
        "residual_config": dict(RESIDUAL_CFG),
        "lexical_control": lex_meta,
        "models": {
            "B_char_lr": _model_block(base_th, base_point, val_prob_path=".cache/campaign2/curlie/val_prob_char_lr.npy"),
            "semantic_residual": _model_block(sem_res["thresholds"], sem_res["point"],
                                              audit=sem_res["audit"], fit_s=sem_res["fit_s"]),
            "lexical_control": _model_block(lex_res["thresholds"], lex_res["point"],
                                            audit=lex_res["audit"], fit_s=lex_res["fit_s"]),
            **{
                f"placebo_shuffled_seed{s}": _model_block(
                    placebo_res[s]["thresholds"], placebo_res[s]["point"],
                    audit=placebo_res[s]["audit"], fit_s=placebo_res[s]["fit_s"])
                for s in placebo_seeds
            },
            "candidate_v0": _model_block(
                cand_full_th, cand_full_point,
                note="semantic residual + rare-predicate rule layer (accepted rules applied)"),
        },
        "rule_layer": {
            "audit": rule_audit,
            "n_specs": len(rule_specs),
            "accepted": [r["rule_id"] for r in rule_audit.get("rules", []) if r.get("accepted")],
        },
        "selection_count": sel.to_dict(),
        "discipline": {
            "test_labels_read": False,
            "test_file_never_opened_by_this_script": True,
            "real_ledger_entries_before": int(ledger_before),
            "real_ledger_entries_after": int(ch.ledger_count(ch.LEDGER_PATH)),
            "real_freeze_existed_before": bool(real_freeze_before),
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
    # save arrays
    arr = {
        "base_val_prob": base_val_prob,
        "semantic_val_prob": sem_res["val_prob"],
        "lexical_val_prob": lex_res["val_prob"],
        "candidate_v0_val_prob": cand_full_prob,
    }
    for s in placebo_seeds:
        arr[f"placebo_seed{s}_val_prob"] = placebo_res[s]["val_prob"]
    np.savez(state_dir / "fit_arrays.npz", **arr)
    _json_dump(state_dir / "fit_state.json", state)
    log(f"fit stage done in {state['fit_runtime_s']}s; saved {state_dir}")
    return state


# --------------------------------------------------------------------------
# eval stage (paired bootstrap)
# --------------------------------------------------------------------------
FAST_METRICS = ["macro_f1", "micro_f1"]
ALL_METRICS = list(ev.MULTILABEL_METRICS)


def run_eval(args) -> dict:
    t_all = time.time()
    state_dir = Path(args.cache_dir)
    state = json.loads((state_dir / "fit_state.json").read_text())
    arrs = np.load(state_dir / "fit_arrays.npz")
    va = ch.load_curlie_split("validation", verify=True)
    y = va.y
    y_single = va.y_single
    n = va.n_rows
    if getattr(args, "val_limit", None):
        n = min(int(args.val_limit), n)
        y = y[:n]
        y_single = y_single[:n]
    base_th = np.asarray(state["base"]["thresholds"], dtype=np.float64)
    base_prob = arrs["base_val_prob"][:n]

    def _th(name):
        return np.asarray(state["models"][name]["thresholds"], dtype=np.float64)

    B = int(args.bootstrap)
    seed_b = int(args.bootstrap_seed)
    log(f"eval stage: val n={n} B={B} seed={seed_b}; comparisons ...")

    def _paired(a_prob, b_prob, th_a, th_b, metrics, label):
        t0 = time.time()
        out = ev.paired_delta_multilabel(
            y, a_prob, b_prob, thresholds_a=th_a, thresholds_b=th_b,
            metrics=metrics, labels=ch.LABEL_NAMES, y_single=y_single,
            B=B, seed=seed_b,
        )
        dt = round(time.time() - t0, 2)
        log(f"  [{label}] Δmacro-F1={out['delta']['macro_f1']:+.5f} "
            f"[{out['ci_low']['macro_f1']:+.5f}, {out['ci_high']['macro_f1']:+.5f}] "
            f"MDE80={out['mde80']['macro_f1']:.5f} ({dt}s)")
        return out

    cand_prob = arrs["candidate_v0_val_prob"][:n]
    sem_prob = arrs["semantic_val_prob"][:n]
    lex_prob = arrs["lexical_val_prob"][:n]
    cand_th = _th("candidate_v0")
    sem_th = _th("semantic_residual")
    lex_th = _th("lexical_control")

    comparisons = {}
    # Main candidate vs base (all 6 metrics incl. guardrails micro-F1/mAP)
    comparisons["candidate_v0-B_char_lr"] = _paired(
        cand_prob, base_prob, cand_th, base_th, ALL_METRICS, "candidate_v0 - B_char_lr")
    # Residual-only vs base (fast metrics)
    comparisons["semantic_residual-B_char_lr"] = _paired(
        sem_prob, base_prob, sem_th, base_th, FAST_METRICS, "semantic_residual - B_char_lr")
    # Rule layer increment (candidate_v0 vs semantic_residual)
    comparisons["candidate_v0-semantic_residual"] = _paired(
        cand_prob, sem_prob, cand_th, sem_th, FAST_METRICS, "candidate_v0 - semantic_residual")
    # P3(a) ablation: defined as base (no semantic residual layer) vs candidate;
    # equivalent to -(candidate_v0 - B_char_lr) in the negative direction; reported via main.
    # P3(b) same-budget lexical control
    comparisons["lexical_control-B_char_lr"] = _paired(
        lex_prob, base_prob, lex_th, base_th, FAST_METRICS, "lexical_control - B_char_lr")
    comparisons["semantic_residual-lexical_control"] = _paired(
        sem_prob, lex_prob, sem_th, lex_th, FAST_METRICS, "semantic_residual - lexical_control")
    # P3(c) placebo shuffled semantic block
    placebo_seeds = [int(x) for x in str(args.placebo_seeds).split(",") if str(x).strip()]
    for s in placebo_seeds:
        pname = f"placebo_shuffled_seed{s}"
        comparisons[f"{pname}-B_char_lr"] = _paired(
            arrs[f"placebo_seed{s}_val_prob"][:n], base_prob, _th(pname), base_th,
            FAST_METRICS, f"{pname} - B_char_lr")

    # gates (discovery val; not test confirmation)
    gates = {
        "P3a_ablation_candidate_vs_base_acceptance": ch.judge_acceptance_from_paired(
            comparisons["candidate_v0-B_char_lr"]),
        "P3a_ablation_candidate_vs_base_P1_val": ch.judge_p1_from_paired(
            comparisons["candidate_v0-B_char_lr"]),
        "P3b_semantic_minus_lexical_acceptance": ch.judge_acceptance_from_paired(
            comparisons["semantic_residual-lexical_control"],
            guardrail_metrics=("micro_f1",)),
        "P3b_semantic_minus_lexical_P1_val": ch.judge_p1_from_paired(
            comparisons["semantic_residual-lexical_control"],
            guardrail_metrics=("micro_f1",)),
        "P3b_note": "mAP CI not bootstrapped for semantic-vs-lexical in v0 (runtime); "
                    "point ΔmAP reported in P3b_mAP_point_delta and main comparison guardrail covers mAP",
        "P3b_mAP_point_delta": float(
            state["models"]["semantic_residual"]["point"]["metrics"]["mAP"]
            - state["models"]["lexical_control"]["point"]["metrics"]["mAP"]),
        "P3c_placebo": {
            f"seed{s}": {
                "delta_macro_f1": comparisons[f"placebo_shuffled_seed{s}-B_char_lr"]["delta"]["macro_f1"],
                "ci_low": comparisons[f"placebo_shuffled_seed{s}-B_char_lr"]["ci_low"]["macro_f1"],
                "ci_high": comparisons[f"placebo_shuffled_seed{s}-B_char_lr"]["ci_high"]["macro_f1"],
                "le_zero": bool(comparisons[f"placebo_shuffled_seed{s}-B_char_lr"]["delta"]["macro_f1"] <= 0),
                "significantly_positive": bool(
                    comparisons[f"placebo_shuffled_seed{s}-B_char_lr"]["ci_low"]["macro_f1"] > 0),
                "significantly_negative": bool(
                    comparisons[f"placebo_shuffled_seed{s}-B_char_lr"]["ci_high"]["macro_f1"] < 0),
            }
            for s in placebo_seeds
        },
        "note": "All gates here are on VAL discovery estimates; test is pristine and unread. "
                "Thresholds for candidate/controls are selected on val (annex discovery policy), "
                "so val deltas are optimistic; only a frozen confirmation test read is confirmatory.",
    }
    p3c = gates["P3c_placebo"]
    seed_rows = [v for k, v in p3c.items() if k.startswith("seed")]
    p3c["all_le_zero"] = all(v["le_zero"] for v in seed_rows)
    p3c["no_significant_positive"] = all(not v["significantly_positive"] for v in seed_rows)
    p3c["mean_delta_macro_f1"] = float(np.mean([v["delta_macro_f1"] for v in seed_rows]))

    # per-class gains/losses from main paired delta
    main = comparisons["candidate_v0-B_char_lr"]
    pc_delta = main["per_class_f1_delta"]
    ordered = sorted(pc_delta.items(), key=lambda kv: kv[1])
    per_class = {
        "base_f1": state["models"]["B_char_lr"]["point"]["per_class_f1"],
        "candidate_v0_f1": state["models"]["candidate_v0"]["point"]["per_class_f1"],
        "semantic_residual_f1": state["models"]["semantic_residual"]["point"]["per_class_f1"],
        "delta_candidate_vs_base": pc_delta,
        "ci_low": main["per_class_f1_ci_low"],
        "ci_high": main["per_class_f1_ci_high"],
        "losses_sorted": [{"class": k, "delta": float(v)} for k, v in ordered if v < 0],
        "gains_sorted": [{"class": k, "delta": float(v)} for k, v in ordered[::-1] if v > 0],
    }

    result = {
        "schema": "campaign2.curlie.residual_v1",
        "generated_utc": ch.now_utc(),
        "harness_version": ch.HARNESS_VERSION,
        "protocol": "Phase 2 Round 3 candidate v0: discovery on train subset -> val; "
                    "test labels never read.",
        "base": state["base"],
        "train_subset": state["train_subset"],
        "semantic": state["semantic"],
        "residual_config": state["residual_config"],
        "lexical_control": state["lexical_control"],
        "models": state["models"],
        "rule_layer": state["rule_layer"],
        "comparisons": comparisons,
        "gates": gates,
        "per_class": per_class,
        "selection_count": state["selection_count"],
        "discipline": state["discipline"] | {
            "real_ledger_entries_after_eval": int(ch.ledger_count(ch.LEDGER_PATH)),
            "val_rows_evaluated": int(n),
        },
        "bootstrap": {"B": B, "seed": seed_b, "shared_resamples": True,
                      "unit": "row (domain, entity-disjoint)", "metrics_main": ALL_METRICS,
                      "metrics_controls": FAST_METRICS},
        "versions": state["versions"],
        "fit_runtime_s": state["fit_runtime_s"],
        "eval_runtime_s": round(time.time() - t_all, 2),
    }
    out_path = Path(args.out)
    _json_dump(out_path, result)
    log(f"eval stage done in {result['eval_runtime_s']}s -> {out_path}")
    return result


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "eval", "all"], default="all")
    ap.add_argument("--n-train-subset", type=int, default=150000)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    ap.add_argument("--placebo-seeds", default="42,43")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--cache-dir", default=str(STATE_DIR))
    ap.add_argument("--val-limit", type=int, default=None,
                    help="debug only: limit val rows for eval stage")
    ap.add_argument("--sem-version", default=None,
                    help="C3 predicate version (env CURLIE_SEM_VERSION; set before import)")
    args = ap.parse_args(argv)
    # argparse leaves --sem-version unknown to parser? add optional pass-through
    out = None
    if args.stage in ("fit", "all"):
        out = run_fit(args)
    if args.stage in ("eval", "all"):
        out = run_eval(args)
    return out


if __name__ == "__main__":
    main()
