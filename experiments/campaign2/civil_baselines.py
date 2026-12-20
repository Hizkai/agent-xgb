"""Civil Comments classic baseline family (C2 Phase-2 R3).

Fit on the fixed 200k train sample (seed 42), evaluate on native validation
(97,320 rows). Test is never read. Metrics follow docs/campaign2/annex_civil_comments.md:
  * primary = toxicity PR-AUC (average precision)
  * composite auxiliary = macro PR-AUC over the 4 primary targets
  * per-target PR-AUC / ROC-AUC / val-tuned macro-F1 / Recall@1%
  * rare targets reported descriptively only

Hyperparameters are selected on validation toxicity PR-AUC (the pre-registered
primary metric), then the selected configuration is refit for all 7 targets.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".cache" / "campaign2" / "civil_comments"
OUT = ROOT / "results" / "campaign2" / "civil_baselines.json"

LABELS = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
]
PRIMARY = ["toxicity", "insult", "obscene", "identity_attack"]
RARE = ["severe_toxicity", "threat", "sexual_explicit"]
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
SEED = 42
TIE_TOL = 0.002


def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    return x


def load_data():
    tr = pd.read_parquet(DIR / "train200k.parquet")
    va = pd.read_parquet(DIR / "validation_dedup.parquet")
    ycols = [f"y_{c}" for c in LABELS]
    return (
        tr["text"].astype(str).to_numpy(),
        va["text"].astype(str).to_numpy(),
        tr[ycols].to_numpy(np.int8),
        va[ycols].to_numpy(np.int8),
    )


def word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w+\b",
        dtype=np.float32,
    )


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=50000,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )


def select_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    y = y.astype(bool)
    n_pos = int(y.sum())
    best_f1, best_t = -1.0, float(THRESHOLDS[0])
    for t in THRESHOLDS:
        pred = score >= t
        tp = int(np.count_nonzero(pred & y))
        fp = int(np.count_nonzero(pred)) - tp
        fn = n_pos - tp
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(t)
    return best_f1, best_t


def _top1pct_metrics(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    n_pos = int(y.sum())
    k = max(1, int(np.ceil(0.01 * len(y))))
    top = np.argsort(-score, kind="mergesort")[:k]
    hits = int(y[top].sum())
    recall = hits / n_pos if n_pos else 0.0
    precision = hits / k
    return float(recall), float(precision)


def eval_probs(y_true: np.ndarray, prob: np.ndarray, name: str) -> dict:
    prob = np.asarray(prob, dtype=np.float64)
    per_task = {}
    thresholds = {}
    for j, label in enumerate(LABELS):
        yj = y_true[:, j]
        pj = prob[:, j]
        f1_tuned, threshold = select_threshold(yj, pj)
        # Direct F1 at 0.5 (same formula, no threshold search).
        pred = pj >= 0.5
        tp = int(np.count_nonzero(pred & yj.astype(bool)))
        fp = int(np.count_nonzero(pred)) - tp
        fn = int(yj.sum()) - tp
        denom = 2 * tp + fp + fn
        f1_05 = (2.0 * tp / denom) if denom else 0.0
        rec1, prec1 = _top1pct_metrics(yj, pj)
        per_task[label] = {
            "positives": int(yj.sum()),
            "positive_rate": round(float(yj.mean()), 6),
            "pr_auc": (
                round(float(average_precision_score(yj, pj)), 6)
                if 0 < int(yj.sum()) < len(yj) else None
            ),
            "roc_auc": (
                round(float(roc_auc_score(yj, pj)), 6)
                if 0 < int(yj.sum()) < len(yj) else None
            ),
            "f1_tuned": round(float(f1_tuned), 6),
            "threshold": round(float(threshold), 2),
            "f1_at_0.5": round(float(f1_05), 6),
            "recall_at_1pct": round(rec1, 6),
            "precision_at_1pct": round(prec1, 6),
        }
        thresholds[label] = round(float(threshold), 2)

    def _mean(metric, subset):
        vals = [per_task[c][metric] for c in subset if per_task[c][metric] is not None]
        return round(float(np.mean(vals)), 6) if vals else None

    return {
        "name": name,
        "n": int(len(y_true)),
        "per_task": per_task,
        "thresholds": thresholds,
        "primary_toxicity_pr_auc": per_task["toxicity"]["pr_auc"],
        "primary_macro_pr_auc": _mean("pr_auc", PRIMARY),
        "primary_macro_roc_auc": _mean("roc_auc", PRIMARY),
        "primary_macro_f1_tuned": _mean("f1_tuned", PRIMARY),
        "primary_macro_f1_at_0.5": _mean("f1_at_0.5", PRIMARY),
        "primary_macro_recall_at_1pct": _mean("recall_at_1pct", PRIMARY),
        "rare_macro_pr_auc": _mean("pr_auc", RARE),
        "rare_macro_roc_auc": _mean("roc_auc", RARE),
        "rare_defined_targets": [
            c for c in RARE if per_task[c]["pr_auc"] is not None
        ],
        "all7_macro_pr_auc": _mean("pr_auc", LABELS),
        "all7_macro_roc_auc": _mean("roc_auc", LABELS),
    }


def fit_logreg(Xtr, y_tr, Xva, C: float) -> np.ndarray:
    probs = np.zeros((Xva.shape[0], y_tr.shape[1]), dtype=np.float32)
    for j in range(y_tr.shape[1]):
        clf = LogisticRegression(
            C=C,
            solver="liblinear",
            max_iter=200,
            tol=1e-3,
            random_state=SEED,
        )
        clf.fit(Xtr, y_tr[:, j])
        probs[:, j] = clf.predict_proba(Xva)[:, 1]
    return probs


def fit_sgd(Xtr, y_tr, Xva, alpha: float) -> np.ndarray:
    probs = np.zeros((Xva.shape[0], y_tr.shape[1]), dtype=np.float32)
    for j in range(y_tr.shape[1]):
        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha,
            max_iter=50,
            tol=1e-4,
            random_state=SEED,
        )
        clf.fit(Xtr, y_tr[:, j])
        probs[:, j] = clf.predict_proba(Xva)[:, 1]
    return probs


def _select_grid(grid: dict, key_name: str, lower_is_better: bool = False) -> str:
    best = max(v["toxicity_pr_auc"] for v in grid.values())
    eligible = [k for k, v in grid.items() if v["toxicity_pr_auc"] >= best - TIE_TOL]
    if lower_is_better:
        return min(eligible, key=lambda k: float(k))
    return max(eligible, key=lambda k: float(k))


def grid_tune(Xtr, Xva, y_tr, y_va, family: str) -> tuple[str, dict]:
    grid = {}
    if family == "logreg":
        values = [0.1, 1.0, 10.0]
        for C in values:
            t = time.time()
            p = fit_logreg(Xtr, y_tr[:, [0]], Xva, C=C)[:, 0]
            ap = float(average_precision_score(y_va, p))
            auc = float(roc_auc_score(y_va, p))
            key = f"{C:g}"
            grid[key] = {
                "value": C,
                "toxicity_pr_auc": round(ap, 6),
                "toxicity_roc_auc": round(auc, 6),
                "fit_predict_s": round(time.time() - t, 1),
            }
            print(f"  grid {family} C={key}: tox AP={ap:.4f} AUC={auc:.4f} "
                  f"({time.time() - t:.1f}s)", flush=True)
        chosen = _select_grid(grid, "C", lower_is_better=True)
    else:
        values = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4]
        for alpha in values:
            t = time.time()
            p = fit_sgd(Xtr, y_tr[:, [0]], Xva, alpha=alpha)[:, 0]
            ap = float(average_precision_score(y_va, p))
            auc = float(roc_auc_score(y_va, p))
            key = f"{alpha:g}"
            grid[key] = {
                "value": alpha,
                "toxicity_pr_auc": round(ap, 6),
                "toxicity_roc_auc": round(auc, 6),
                "fit_predict_s": round(time.time() - t, 1),
            }
            print(f"  grid {family} alpha={key}: tox AP={ap:.4f} AUC={auc:.4f} "
                  f"({time.time() - t:.1f}s)", flush=True)
        chosen = _select_grid(grid, "alpha", lower_is_better=False)
    return chosen, grid


def main() -> None:
    t_all = time.time()
    tr_text, va_text, y_tr, y_va = load_data()
    np.save(DIR / "val_y.npy", y_va)
    audit_path = ROOT / "results" / "campaign2" / "civil_audit.json"
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else {}
    removed_val = (
        audit.get("duplicates", {}).get("deduplication", {}).get("removed_val_rows")
    )
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data": {
            "train_rows": int(len(tr_text)),
            "val_rows": int(len(va_text)),
            "train_source": "native train shard 0; fixed 200k stratified sample seed 42",
            "validation_source": "native validation after pre-registered train-priority exact dedup",
            "raw_validation_rows": 97320,
            "removed_validation_duplicates": removed_val,
            "test_labels_read": False,
            "test_downloaded": False,
            "labels": LABELS,
            "undefined_targets_on_val": [
                c for j, c in enumerate(LABELS) if int(y_va[:, j].sum()) == 0
            ],
            "primary_tasks": PRIMARY,
            "rare_tasks": RARE,
            "primary_metric": "toxicity PR-AUC (average precision)",
            "threshold_policy": "per-target val F1 max over 0.05..0.95 step 0.05; ties -> smallest threshold",
            "grid_policy": "fit toxicity only on train200k; select by val toxicity PR-AUC (tie tol 0.002); refit all 7 targets",
        },
        "models": {},
        "grids": {},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def save():
        out["runtime_s"] = round(time.time() - t_all, 1)
        OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))

    # ---- B_maj: train priors ----
    priors = y_tr.mean(axis=0).astype(np.float32)
    p_maj = np.tile(priors, (len(va_text), 1))
    out["models"]["B_maj"] = eval_probs(y_va, p_maj, "B_maj")
    out["models"]["B_maj"]["note"] = "per-target train prior probability; thresholds tuned on val"
    save()
    print(f"B_maj tox AP={out['models']['B_maj']['primary_toxicity_pr_auc']:.4f}", flush=True)

    # ---- word TF-IDF (1,2) ----
    t = time.time()
    vec_w = word_vectorizer()
    Xw_tr = vec_w.fit_transform(tr_text)
    Xw_va = vec_w.transform(va_text)
    print(f"word TF-IDF {Xw_tr.shape} nnz={Xw_tr.nnz:,} ({time.time() - t:.1f}s)", flush=True)

    chosen_w_sgd, grid_w_sgd = grid_tune(Xw_tr, Xw_va, y_tr, y_va[:, 0], "sgd")
    out["grids"]["B_word_sgd"] = {"grid": grid_w_sgd, "chosen": chosen_w_sgd}
    t = time.time()
    p = fit_sgd(Xw_tr, y_tr, Xw_va, alpha=float(chosen_w_sgd))
    r = eval_probs(y_va, p, "B_word_sgd")
    r["alpha"] = float(chosen_w_sgd)
    r["fit_predict_all7_s"] = round(time.time() - t, 1)
    out["models"]["B_word_sgd"] = r
    np.save(DIR / "val_prob_word_sgd.npy", p)
    save()
    print(f"B_word_sgd tox AP={r['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={r['primary_macro_pr_auc']:.4f}", flush=True)

    chosen_w_lr, grid_w_lr = grid_tune(Xw_tr, Xw_va, y_tr[:, [0]], y_va[:, 0], "logreg")
    out["grids"]["B_word_lr"] = {"grid": grid_w_lr, "chosen": chosen_w_lr}
    t = time.time()
    p = fit_logreg(Xw_tr, y_tr, Xw_va, C=float(chosen_w_lr))
    r = eval_probs(y_va, p, "B_word_lr")
    r["C"] = float(chosen_w_lr)
    r["fit_predict_all7_s"] = round(time.time() - t, 1)
    out["models"]["B_word_lr"] = r
    np.save(DIR / "val_prob_word_lr.npy", p)
    save()
    print(f"B_word_lr C={chosen_w_lr} tox AP={r['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={r['primary_macro_pr_auc']:.4f}", flush=True)

    # ---- char TF-IDF (3,5) ----
    t = time.time()
    vec_c = char_vectorizer()
    Xc_tr = vec_c.fit_transform(tr_text)
    Xc_va = vec_c.transform(va_text)
    print(f"char TF-IDF {Xc_tr.shape} nnz={Xc_tr.nnz:,} ({time.time() - t:.1f}s)", flush=True)

    chosen_c_sgd, grid_c_sgd = grid_tune(Xc_tr, Xc_va, y_tr, y_va[:, 0], "sgd")
    out["grids"]["B_char_sgd"] = {"grid": grid_c_sgd, "chosen": chosen_c_sgd}
    t = time.time()
    p = fit_sgd(Xc_tr, y_tr, Xc_va, alpha=float(chosen_c_sgd))
    r = eval_probs(y_va, p, "B_char_sgd")
    r["alpha"] = float(chosen_c_sgd)
    r["fit_predict_all7_s"] = round(time.time() - t, 1)
    out["models"]["B_char_sgd"] = r
    np.save(DIR / "val_prob_char_sgd.npy", p)
    save()
    print(f"B_char_sgd tox AP={r['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={r['primary_macro_pr_auc']:.4f}", flush=True)

    chosen_c_lr, grid_c_lr = grid_tune(Xc_tr, Xc_va, y_tr[:, [0]], y_va[:, 0], "logreg")
    out["grids"]["B_char_lr"] = {"grid": grid_c_lr, "chosen": chosen_c_lr}
    t = time.time()
    p = fit_logreg(Xc_tr, y_tr, Xc_va, C=float(chosen_c_lr))
    r = eval_probs(y_va, p, "B_char_lr")
    r["C"] = float(chosen_c_lr)
    r["fit_predict_all7_s"] = round(time.time() - t, 1)
    out["models"]["B_char_lr"] = r
    np.save(DIR / "val_prob_char_lr.npy", p)
    save()
    print(f"B_char_lr C={chosen_c_lr} tox AP={r['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={r['primary_macro_pr_auc']:.4f}", flush=True)

    # ---- char+word union (strong linear baseline) ----
    Xcw_tr = sp.hstack([Xc_tr, Xw_tr], format="csr")
    Xcw_va = sp.hstack([Xc_va, Xw_va], format="csr")
    print(f"union TF-IDF {Xcw_tr.shape} nnz={Xcw_tr.nnz:,}", flush=True)
    del Xc_tr, Xc_va

    chosen_cw_sgd, grid_cw_sgd = grid_tune(Xcw_tr, Xcw_va, y_tr, y_va[:, 0], "sgd")
    out["grids"]["B_charword_sgd"] = {"grid": grid_cw_sgd, "chosen": chosen_cw_sgd}
    t = time.time()
    p = fit_sgd(Xcw_tr, y_tr, Xcw_va, alpha=float(chosen_cw_sgd))
    r = eval_probs(y_va, p, "B_charword_sgd")
    r["alpha"] = float(chosen_cw_sgd)
    r["fit_predict_all7_s"] = round(time.time() - t, 1)
    out["models"]["B_charword_sgd"] = r
    np.save(DIR / "val_prob_charword_sgd.npy", p)
    save()
    print(f"B_charword_sgd tox AP={r['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={r['primary_macro_pr_auc']:.4f}", flush=True)

    chosen_cw_lr, grid_cw_lr = grid_tune(Xcw_tr, Xcw_va, y_tr[:, [0]], y_va[:, 0], "logreg")
    out["grids"]["B_charword_lr"] = {"grid": grid_cw_lr, "chosen": chosen_cw_lr}
    t = time.time()
    p = fit_logreg(Xcw_tr, y_tr, Xcw_va, C=float(chosen_cw_lr))
    r = eval_probs(y_va, p, "B_charword_lr")
    r["C"] = float(chosen_cw_lr)
    r["fit_predict_all7_s"] = round(time.time() - t, 1)
    out["models"]["B_charword_lr"] = r
    np.save(DIR / "val_prob_charword_lr.npy", p)
    save()
    print(f"B_charword_lr C={chosen_cw_lr} tox AP={r['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={r['primary_macro_pr_auc']:.4f}", flush=True)

    # ---- freeze strongest classic baseline (annex: highest val toxicity PR-AUC) ----
    classic = ["B_maj", "B_word_sgd", "B_word_lr", "B_char_sgd", "B_char_lr",
               "B_charword_sgd", "B_charword_lr"]
    best = max(classic, key=lambda k: out["models"][k]["primary_toxicity_pr_auc"])
    bm = out["models"][best]
    out["strongest_classic_baseline"] = {
        "name": best,
        "selection_metric": "validation toxicity PR-AUC (annex B §2/§3)",
        "primary_toxicity_pr_auc": bm["primary_toxicity_pr_auc"],
        "primary_macro_pr_auc": bm["primary_macro_pr_auc"],
        "primary_macro_roc_auc": bm["primary_macro_roc_auc"],
        "primary_macro_f1_tuned": bm["primary_macro_f1_tuned"],
        "primary_macro_f1_at_0.5": bm["primary_macro_f1_at_0.5"],
        "thresholds": bm["thresholds"],
    }
    save()
    print(f"\nSTRONGEST={best} toxAP={bm['primary_toxicity_pr_auc']:.4f} "
          f"4macroAP={bm['primary_macro_pr_auc']:.4f}", flush=True)
    print(f"wrote {OUT} ({out['runtime_s']}s)", flush=True)


if __name__ == "__main__":
    main()
