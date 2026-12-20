"""Curlie semantic predicates v1 -> features -> models: first increment experiment (C3, Phase 2 R2).

Discovery only: fit on train, evaluate on validation.  The test split is never read.

Models
  B_maj                       majority class
  B_tfidf                     char_wb 2-5 TF-IDF + logistic regression (strong classic baseline)
  B_xgb_svd                   SVD(128) of the char TF-IDF + structural block -> XGB
  sem_rule                    zero-training rule vote over the a-priori predicates
  sem_lr / sem_xgb            LR / XGB on the semantic predicate matrix
  B_tfidf+sem                 char TF-IDF (+) semantic predicates -> LR
  B_xgb_svd+sem               SVD + structural + semantic -> XGB
Metric: accuracy and macro-F1 on val; paired bootstrap (B=2000) of the deltas.

Run: ``uv run python -I experiments/campaign2/curlie_semantic_exp.py [--out results/campaign2/curlie_semantic_v1.json]``
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import xgboost as xgb

import os  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# the semantic module reads its version (v1 / v1.1) from the environment at import time
if "--version" in sys.argv:
    os.environ["CURLIE_SEM_VERSION"] = sys.argv[sys.argv.index("--version") + 1]
from experiments.campaign2 import curlie_semantic as cs  # noqa: E402

DATA = ROOT / ".cache" / "campaign2" / "curlie_c3_data"
SEED = 42
B = 2000
N_CLASSES = 14


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load(split: str) -> tuple[pd.Series, np.ndarray]:
    df = pd.read_parquet(DATA / split / f"{split}.parquet")
    df = df[df["labels"].apply(len) == 1].reset_index(drop=True)
    y = np.array([int(x[0]) for x in df["labels"]], dtype=np.int64)
    return df["domain"].astype(str), y


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0))}


def per_class_f1(y: np.ndarray, pred: np.ndarray) -> list[float]:
    return [float(v) for v in f1_score(y, pred, average=None, labels=list(range(N_CLASSES)), zero_division=0)]


def boot_delta(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, B: int = B, seed: int = 20261220) -> dict:
    """Paired bootstrap over rows for accuracy and macro-F1 (shared resamples)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    da, df1 = np.empty(B), np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        yt = y[idx]
        cm_a = np.bincount(yt * N_CLASSES + pa[idx], minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
        cm_b = np.bincount(yt * N_CLASSES + pb[idx], minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
        da[b] = (np.trace(cm_a) - np.trace(cm_b)) / n
        df1[b] = _macro_f1(cm_a) - _macro_f1(cm_b)
    out = {}
    for name, d, pt in (("accuracy", da, float((pa == y).mean() - (pb == y).mean())),
                        ("macro_f1", df1, float(f1_score(y, pa, average="macro", zero_division=0)
                                                - f1_score(y, pb, average="macro", zero_division=0)))):
        lo, hi = np.quantile(d, [0.025, 0.975])
        se = float(d.std(ddof=1))
        out[name] = {"delta": pt, "ci_low": float(lo), "ci_high": float(hi), "se": se, "mde80": 2.8 * se,
                     "p_two_sided": min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))}
    return out


def _macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    den = 2 * tp + fp + fn
    return float(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "campaign2" / "curlie_semantic_v1.json"))
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()
    t_all = time.time()
    tr_dom, y_tr = load("train")
    va_dom, y_va = load("validation")
    log(f"train {len(y_tr)} / val {len(y_va)} single-label rows; predicates {len(cs.PREDICATE_META)}")

    # ---- semantic + structural matrices ---------------------------------
    F_tr = cs.semantic_features(tr_dom.tolist())
    F_va = cs.semantic_features(va_dom.tolist())
    sem_cols = [c for c in cs.SEMANTIC_COLUMNS if c in F_tr.columns]
    S_tr, S_va = F_tr[sem_cols].to_numpy(np.float32), F_va[sem_cols].to_numpy(np.float32)
    T_tr, T_va = F_tr[cs.STRUCT_COLUMNS].to_numpy(np.float32), F_va[cs.STRUCT_COLUMNS].to_numpy(np.float32)

    # predicate statistics on train
    pred_rows = []
    for j, m in enumerate(cs.PREDICATE_META):
        if m["id"] not in sem_cols:
            continue
        hit = S_tr[:, j] > 0
        n = int(hit.sum())
        cnt = np.bincount(y_tr[hit], minlength=N_CLASSES) if n else np.zeros(N_CLASSES)
        pred_rows.append({"id": m["id"], "kind": m["kind"], "expected_class": m["expected_class"],
                          "meaning": m["meaning"], "n_terms": m["n_terms"], "n_hit_train": n,
                          "coverage_train": n / len(y_tr),
                          "precision_expected": float(cnt[m["expected_class"]] / n) if n else None,
                          "argmax_class": int(cnt.argmax()) if n else None,
                          "argmax_share": float(cnt.max() / n) if n else None})
    log("predicate stats done")

    results: dict = {"tag": args.tag, "semantic_version": cs.VERSION, "protocol": "fit train -> evaluate validation; test never read",
                     "n_train": len(y_tr), "n_val": len(y_va), "n_predicates": len(sem_cols),
                     "class_names": cs.CLASS_NAMES, "class_prior_train": (np.bincount(y_tr) / len(y_tr)).tolist(),
                     "predicates": pred_rows, "models": {}, "deltas": {}}

    def record(name: str, pred: np.ndarray, extra: dict | None = None) -> np.ndarray:
        m = metrics(y_va, pred)
        m["per_class_f1"] = per_class_f1(y_va, pred)
        if extra:
            m.update(extra)
        results["models"][name] = m
        log(f"{name:18s} acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")
        return pred

    preds: dict[str, np.ndarray] = {}
    preds["B_maj"] = record("B_maj", np.full(len(y_va), int(np.bincount(y_tr).argmax())))

    # ---- rule vote (no training) ----------------------------------------
    exp_cls = np.array([m["expected_class"] for m in cs.PREDICATE_META if m["id"] in sem_cols])
    per_class = np.bincount(exp_cls, minlength=N_CLASSES).astype(float)
    prior = np.bincount(y_tr, minlength=N_CLASSES) / len(y_tr)
    votes = np.zeros((len(y_va), N_CLASSES), dtype=np.float32)
    for c in range(N_CLASSES):
        votes[:, c] = S_va[:, exp_cls == c].sum(1) / max(per_class[c], 1.0)
    preds["sem_rule"] = record("sem_rule", (votes + 1e-3 * prior).argmax(1))

    # ---- semantic-only models -------------------------------------------
    t0 = time.time()
    lr_sem = LogisticRegression(C=1.0, max_iter=400, random_state=SEED).fit(S_tr, y_tr)
    preds["sem_lr"] = record("sem_lr", lr_sem.predict(S_va), {"fit_s": round(time.time() - t0, 1)})
    xgb_params = dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist", random_state=SEED, n_jobs=8, objective="multi:softprob", num_class=N_CLASSES)
    t0 = time.time()
    m_sem = xgb.XGBClassifier(**xgb_params).fit(S_tr, y_tr)
    preds["sem_xgb"] = record("sem_xgb", m_sem.predict(S_va), {"fit_s": round(time.time() - t0, 1)})

    # ---- classic baselines ----------------------------------------------
    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, dtype=np.float32)
    Xtr = vec.fit_transform(tr_dom)
    Xva = vec.transform(va_dom)
    log(f"char TF-IDF {Xtr.shape} in {time.time() - t0:.1f}s")
    t0 = time.time()
    lr_base = LogisticRegression(C=1.0, max_iter=100, tol=1e-3, random_state=SEED).fit(Xtr, y_tr)
    preds["B_tfidf"] = record("B_tfidf", lr_base.predict(Xva), {"n_features": int(Xtr.shape[1]), "fit_s": round(time.time() - t0, 1)})
    t0 = time.time()
    lr_comb = LogisticRegression(C=1.0, max_iter=100, tol=1e-3, random_state=SEED).fit(sp.hstack([Xtr, sp.csr_matrix(S_tr)]), y_tr)
    preds["B_tfidf+sem"] = record("B_tfidf+sem", lr_comb.predict(sp.hstack([Xva, sp.csr_matrix(S_va)])),
                                  {"n_features": int(Xtr.shape[1] + S_tr.shape[1]), "fit_s": round(time.time() - t0, 1)})
    t0 = time.time()
    svd = TruncatedSVD(n_components=64, random_state=SEED).fit(Xtr)
    Ztr, Zva = svd.transform(Xtr).astype(np.float32), svd.transform(Xva).astype(np.float32)
    log(f"SVD done in {time.time() - t0:.1f}s (EVR {svd.explained_variance_ratio_.sum():.3f})")
    t0 = time.time()
    m_base = xgb.XGBClassifier(**xgb_params).fit(np.hstack([Ztr, T_tr]), y_tr)
    preds["B_xgb_svd"] = record("B_xgb_svd", m_base.predict(np.hstack([Zva, T_va])), {"fit_s": round(time.time() - t0, 1)})
    t0 = time.time()
    m_comb = xgb.XGBClassifier(**xgb_params).fit(np.hstack([Ztr, T_tr, S_tr]), y_tr)
    preds["B_xgb_svd+sem"] = record("B_xgb_svd+sem", m_comb.predict(np.hstack([Zva, T_va, S_va])), {"fit_s": round(time.time() - t0, 1)})

    # ---- paired bootstrap deltas ----------------------------------------
    for a, b in (("sem_rule", "B_maj"), ("sem_xgb", "B_tfidf"), ("B_tfidf+sem", "B_tfidf"),
                 ("B_xgb_svd+sem", "B_xgb_svd")):
        d = boot_delta(y_va, preds[a], preds[b])
        results["deltas"][f"{a} - {b}"] = d
        log(f"Δ {a:14s} - {b:12s} acc {d['accuracy']['delta']:+.4f} [{d['accuracy']['ci_low']:+.4f},{d['accuracy']['ci_high']:+.4f}]"
            f"  macro-F1 {d['macro_f1']['delta']:+.4f} [{d['macro_f1']['ci_low']:+.4f},{d['macro_f1']['ci_high']:+.4f}]")

    # ---- error analysis: weakest classes of the semantic-only model -------
    pc = results["models"]["sem_xgb"]["per_class_f1"]
    order = np.argsort(pc)
    err = {"sem_xgb_weakest_classes": [{"class": int(c), "name": cs.CLASS_NAMES[c], "f1": pc[c],
                                        "prior": float(prior[c])} for c in order[:5]]}
    conf = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(conf, (y_va, preds["sem_xgb"]), 1)
    pairs = []
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if i != j and conf[i, j] > 0:
                pairs.append((int(conf[i, j]), i, j))
    pairs.sort(reverse=True)
    err["top_confusions_sem_xgb"] = [{"true": cs.CLASS_NAMES[i], "pred": cs.CLASS_NAMES[j], "n": n} for n, i, j in pairs[:12]]
    # sample domains of the weakest classes (train) for the growth round
    samples = {}
    for c in order[:4]:
        idx = np.flatnonzero(y_tr == c)
        rng = np.random.default_rng(SEED + int(c))
        sel = rng.choice(idx, size=min(60, len(idx)), replace=False)
        samples[cs.CLASS_NAMES[int(c)]] = [f"{tr_dom.iloc[i]}" for i in sel]
    err["weak_class_train_samples"] = samples
    results["error_analysis"] = err
    results["runtime_s"] = round(time.time() - t_all, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    log(f"wrote {args.out} in {time.time() - t_all:.1f}s")
    print(json.dumps({k: {m: round(v[m], 4) for m in ("accuracy", "macro_f1")} for k, v in results["models"].items()}, indent=1))
    print(json.dumps(err["sem_xgb_weakest_classes"], indent=1))
    print(json.dumps(err["top_confusions_sem_xgb"][:8], indent=1))


if __name__ == "__main__":
    main()
