"""Curlie classic baseline family (Phase-2 Round 2, C2).

Discovery only: fit on native train (566,826), evaluate on native validation
(161,950). Test labels are never read (test is reserved for confirmation).

Policy follows docs/campaign2/annex_curlie.md:
  * 14 independent OvR binary labels
  * primary metric = macro-F1 with per-class threshold tuned on val
    (grid 0.05..0.95 step 0.05; ties -> smallest threshold)
  * auxiliary: micro-F1, mAP, macro-AUC, exact-match, single-label accuracy
  * fixed-0.5 threshold reported as sensitivity

Hyperparameter grids are evaluated on a fixed 100k-train / 30k-val subsample
(selected by val macro-F1, tie tolerance 0.003 -> simpler/smaller regularizer),
then the selected configuration is refit on the full 566,826 train rows.
"""

from __future__ import annotations

import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".cache" / "campaign2" / "curlie"
OUT = ROOT / "results" / "campaign2" / "curlie_baselines.json"
LABELS = [
    "Arts", "Business", "Computers", "Games", "Health", "Home",
    "Kids and Teens", "News", "Recreation", "Reference", "Science",
    "Shopping", "Society", "Sports",
]
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)
SUB_TR = 100000
SUB_VA = 30000
TIE_TOL = 0.003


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
    tr = pd.read_parquet(DIR / "unified_train.parquet")
    va = pd.read_parquet(DIR / "unified_validation.parquet")
    ycols = [f"y_{j}" for j in range(14)]
    return (
        tr["domain"].to_numpy(),
        va["domain"].to_numpy(),
        tr[ycols].to_numpy(np.int8),
        va[ycols].to_numpy(np.int8),
        tr["y_single"].to_numpy(np.int8),
        va["y_single"].to_numpy(np.int8),
    )


def select_thresholds(y_true: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Per-class F1-maximizing threshold on val; ties -> smallest threshold."""
    chosen = []
    for j in range(y_true.shape[1]):
        yj = y_true[:, j].astype(bool)
        pj = prob[:, j]
        n_pos = int(np.count_nonzero(yj))
        best_f1, best_t = -1.0, float(THRESHOLDS[0])
        for t in THRESHOLDS:
            pred = pj >= t
            tp = int(np.count_nonzero(pred & yj))
            fp = int(np.count_nonzero(pred)) - tp
            fn = n_pos - tp
            denom = 2 * tp + fp + fn
            f1 = (2.0 * tp / denom) if denom else 0.0
            if f1 > best_f1 + 1e-12:
                best_f1, best_t = f1, float(t)
        chosen.append(best_t)
    return np.asarray(chosen, dtype=np.float64)


def eval_scores(y_true, y_single, prob, name, thresholds=None):
    prob = np.asarray(prob, dtype=np.float64)
    if thresholds is None:
        thresholds = select_thresholds(y_true, prob)
    pred = prob >= thresholds[None, :]
    pred05 = prob >= 0.5
    single_mask = y_true.sum(1) == 1
    argmax = prob.argmax(1)
    f1_tuned = f1_score(y_true, pred, average=None, zero_division=0)
    f1_05 = f1_score(y_true, pred05, average=None, zero_division=0)
    out = {
        "name": name,
        "n": int(len(y_true)),
        "macro_f1": float(np.mean(f1_tuned)),
        "micro_f1": float(f1_score(y_true, pred, average="micro", zero_division=0)),
        "macro_f1_at_0.5": float(np.mean(f1_05)),
        "micro_f1_at_0.5": float(f1_score(y_true, pred05, average="micro", zero_division=0)),
        "mAP": float(np.mean([average_precision_score(y_true[:, j], prob[:, j]) for j in range(14)])),
        "macro_auc": float(np.mean([roc_auc_score(y_true[:, j], prob[:, j]) for j in range(14)])),
        "exact_match": float(np.mean(np.all(pred == y_true, axis=1))),
        "hamming_accuracy": float(np.mean(pred == y_true)),
        "accuracy_argmax_all_rows": float(np.mean(argmax == y_single)),
        "accuracy_argmax_single_label_rows": float(np.mean(argmax[single_mask] == y_single[single_mask])),
        "thresholds": [round(float(t), 2) for t in thresholds],
        "per_class_f1": {LABELS[j]: round(float(f1_tuned[j]), 4) for j in range(14)},
        "per_class_f1_at_0.5": {LABELS[j]: round(float(f1_05[j]), 4) for j in range(14)},
        "per_class_ap": {
            LABELS[j]: round(float(average_precision_score(y_true[:, j], prob[:, j])), 4)
            for j in range(14)
        },
        "per_class_auc": {
            LABELS[j]: round(float(roc_auc_score(y_true[:, j], prob[:, j])), 4)
            for j in range(14)
        },
    }
    return out, thresholds


def fit_ovr_lr(X, y, C, max_iter=300):
    clf = OneVsRestClassifier(
        LogisticRegression(C=C, solver="liblinear", max_iter=max_iter, random_state=42)
    )
    clf.fit(X, y)
    return clf


def fit_ovr_sgd(X, y, alpha, max_iter=40, class_weight=None):
    clf = OneVsRestClassifier(
        SGDClassifier(
            loss="log_loss", alpha=alpha, max_iter=max_iter,
            random_state=42, class_weight=class_weight, n_jobs=1,
        ),
        n_jobs=-1,
    )
    clf.fit(X, y)
    return clf


def structured_frame(domains_train, domains_val):
    def tld(s):
        s = s.strip().lower().rstrip(".")
        return s.rsplit(".", 1)[-1] if "." in s else "<none>"

    tld_tr = [tld(x) for x in domains_train]
    tld_va = [tld(x) for x in domains_val]
    freq = pd.Series(tld_tr).value_counts()
    top_tlds = list(freq.head(60).index)
    tld_freq_map = {k: float(np.log1p(v)) for k, v in freq.items()}

    def feats(doms, tlds):
        d = pd.Series([x.strip().lower() for x in doms])
        n_dots = d.str.count(r"\.").to_numpy()
        n_len = d.str.len().to_numpy()
        n_digit = d.str.count(r"\d").to_numpy()
        n_hyphen = d.str.count("-").to_numpy()
        n_under = d.str.count("_").to_numpy()
        n_letter = d.str.count(r"[a-z]").to_numpy()
        n_vowel = d.str.count(r"[aeiou]").to_numpy()
        has_www = d.str.startswith("www.").to_numpy().astype(np.float32)
        has_xn = d.str.contains("xn--", regex=False).to_numpy().astype(np.float32)
        n_tok = d.str.count(r"[a-z0-9]+").to_numpy()
        segs = d.str.split(".").to_list()
        first_len = np.array([len(s[0]) if s else 0 for s in segs], dtype=np.float32)
        last_len = np.array([len(s[-1]) if s else 0 for s in segs], dtype=np.float32)
        max_tok, mean_tok, uniq_chars = [], [], []
        for s in d:
            toks = re.findall(r"[a-z0-9]+", s)
            lens = [len(t) for t in toks] or [0]
            max_tok.append(max(lens))
            mean_tok.append(float(np.mean(lens)))
            uniq_chars.append(len(set(s)))
        base = np.column_stack([
            n_len, n_dots, n_dots + 1, n_digit, n_digit / np.maximum(n_len, 1),
            n_hyphen, n_under, n_letter, n_letter / np.maximum(n_len, 1),
            n_vowel, n_vowel / np.maximum(n_len, 1), np.array(uniq_chars),
            n_tok, np.array(max_tok), np.array(mean_tok), first_len, last_len,
            has_www, has_xn,
            np.array([tld_freq_map.get(t, 0.0) for t in tlds]),
            np.array([len(t) for t in tlds]),
        ]).astype(np.float32)
        oh = np.zeros((len(doms), len(top_tlds)), dtype=np.float32)
        idx = {t: j for j, t in enumerate(top_tlds)}
        for i, t in enumerate(tlds):
            j = idx.get(t)
            if j is not None:
                oh[i, j] = 1.0
        return np.hstack([base, oh])

    return feats(domains_train, tld_tr), feats(domains_val, tld_va)


def fit_xgb_multilabel(Xtr, ytr, Xva, n_estimators=120, max_depth=6):
    probs = np.zeros((len(Xva), 14), dtype=np.float32)
    for j in range(14):
        clf = xgb.XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, n_jobs=8, tree_method="hist",
            random_state=42, eval_metric="logloss",
        )
        clf.fit(Xtr, ytr[:, j])
        probs[:, j] = clf.predict_proba(Xva)[:, 1]
    return probs


def _choose(grid: dict, key_name: str = "C"):
    best_val = max(r["macro_f1_sub"] for r in grid.values())
    eligible = [k for k, r in grid.items() if r["macro_f1_sub"] >= best_val - TIE_TOL]
    return min(eligible, key=lambda k: float(k))


def main() -> None:
    t_all = time.time()
    dom_tr, dom_va, ytr, yva, ys_tr, ys_va = load_data()
    out = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data": {
            "train_rows": int(len(dom_tr)), "val_rows": int(len(dom_va)),
            "n_labels": 14, "test_labels_read": False,
            "label_names": LABELS,
            "normalization": "lowercase; strip leading 'www.' (Curlie annex §1.1)",
            "threshold_policy": "per-class val F1 max over {0.05..0.95}; ties -> smallest threshold",
            "metric_primary": "macro-F1 @ val-tuned thresholds",
            "grid_selection": f"grid on {SUB_TR} train / {SUB_VA} val subsample; final fit on full train; tie tol {TIE_TOL} -> smaller C/alpha",
        },
        "models": {},
        "grids": {},
    }
    def _save():
        out["runtime_s"] = round(time.time() - t_all, 1)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(_j(out), indent=2, ensure_ascii=False))
    rng = np.random.default_rng(42)
    sub_tr = rng.choice(len(dom_tr), SUB_TR, replace=False)
    sub_va = rng.choice(len(dom_va), SUB_VA, replace=False)
    print(f"loaded train={len(dom_tr)} val={len(dom_va)}; grid subsample {SUB_TR}/{SUB_VA}", flush=True)

    # ---- B_maj: class priors -> threshold policy ----
    priors = ytr.mean(0).astype(np.float32)
    r_maj, _ = eval_scores(yva, ys_va, np.tile(priors, (len(dom_va), 1)), "B_maj")
    r_maj["note"] = "per-class train prior probability; thresholds tuned on val"
    out["models"]["B_maj"] = r_maj
    _save()
    print(f"B_maj macroF1={r_maj['macro_f1']:.4f} acc={r_maj['accuracy_argmax_all_rows']:.4f}", flush=True)

    # ---- char TF-IDF (2-5, <=50k) ----
    t = time.time()
    vec_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), max_features=50000,
        min_df=3, sublinear_tf=True,
    )
    Xtr_c = vec_char.fit_transform(dom_tr)
    Xva_c = vec_char.transform(dom_va)
    print(f"char tfidf {Xtr_c.shape} nnz={Xtr_c.nnz} ({time.time()-t:.1f}s)", flush=True)

    # B_char LR: grid C on subsample, refit selected C on full train
    grid = {}
    for C in [0.1, 1.0, 10.0]:
        clf = fit_ovr_lr(Xtr_c[sub_tr], ytr[sub_tr], C=C)
        p = clf.predict_proba(Xva_c[sub_va]).astype(np.float32)
        r, _ = eval_scores(yva[sub_va], ys_va[sub_va], p, f"C={C:g}")
        grid[str(C)] = {"C": C, "macro_f1_sub": r["macro_f1"], "mAP_sub": r["mAP"]}
        print(f"  char LR sub C={C:g} macroF1={r['macro_f1']:.4f} mAP={r['mAP']:.4f}", flush=True)
    chosen_c = _choose(grid)
    out["grids"]["B_char_lr"] = {"grid": grid, "chosen": chosen_c}
    t = time.time()
    p = fit_ovr_lr(Xtr_c, ytr, C=float(chosen_c)).predict_proba(Xva_c).astype(np.float32)
    r, _ = eval_scores(yva, ys_va, p, "B_char_lr")
    r["C"] = float(chosen_c)
    r["fit_predict_s"] = round(time.time() - t, 1)
    out["models"]["B_char_lr"] = r
    np.save(DIR / "val_prob_char_lr.npy", p)
    print(f"B_char_lr C={chosen_c} macroF1={r['macro_f1']:.4f} mAP={r['mAP']:.4f} "
          f"AUC={r['macro_auc']:.4f} acc={r['accuracy_argmax_all_rows']:.4f} ({time.time()-t:.1f}s)", flush=True)
    _save()

    # B_char SGD: alpha grid on subsample
    grid = {}
    for alpha in [3e-7, 3e-6, 1e-5]:
        clf = fit_ovr_sgd(Xtr_c[sub_tr], ytr[sub_tr], alpha=alpha)
        p = clf.predict_proba(Xva_c[sub_va]).astype(np.float32)
        r, _ = eval_scores(yva[sub_va], ys_va[sub_va], p, f"alpha={alpha:g}")
        grid[f"{alpha:g}"] = {"alpha": alpha, "macro_f1_sub": r["macro_f1"], "mAP_sub": r["mAP"]}
    chosen_a = _choose(grid)
    out["grids"]["B_char_sgd"] = {"grid": grid, "chosen": chosen_a}
    t = time.time()
    p = fit_ovr_sgd(Xtr_c, ytr, alpha=float(chosen_a)).predict_proba(Xva_c).astype(np.float32)
    r, _ = eval_scores(yva, ys_va, p, "B_char_sgd")
    r["alpha"] = float(chosen_a)
    r["fit_predict_s"] = round(time.time() - t, 1)
    out["models"]["B_char_sgd"] = r
    np.save(DIR / "val_prob_char_sgd.npy", p)
    print(f"B_char_sgd a={chosen_a} macroF1={r['macro_f1']:.4f} mAP={r['mAP']:.4f} ({time.time()-t:.1f}s)", flush=True)
    _save()

    # ---- word TF-IDF (1-2, <=50k) ----
    t = time.time()
    vec_word = TfidfVectorizer(
        analyzer="word", token_pattern=r"[a-z0-9]+", ngram_range=(1, 2),
        max_features=50000, min_df=3, sublinear_tf=True,
    )
    Xtr_w = vec_word.fit_transform(dom_tr)
    Xva_w = vec_word.transform(dom_va)
    print(f"word tfidf {Xtr_w.shape} nnz={Xtr_w.nnz} ({time.time()-t:.1f}s)", flush=True)
    grid = {}
    for C in [0.1, 1.0, 10.0]:
        clf = fit_ovr_lr(Xtr_w[sub_tr], ytr[sub_tr], C=C)
        p = clf.predict_proba(Xva_w[sub_va]).astype(np.float32)
        r, _ = eval_scores(yva[sub_va], ys_va[sub_va], p, f"C={C:g}")
        grid[str(C)] = {"C": C, "macro_f1_sub": r["macro_f1"], "mAP_sub": r["mAP"]}
    chosen_wc = _choose(grid)
    out["grids"]["B_word_lr"] = {"grid": grid, "chosen": chosen_wc}
    t = time.time()
    p = fit_ovr_lr(Xtr_w, ytr, C=float(chosen_wc)).predict_proba(Xva_w).astype(np.float32)
    r, _ = eval_scores(yva, ys_va, p, "B_word_lr")
    r["C"] = float(chosen_wc)
    r["fit_predict_s"] = round(time.time() - t, 1)
    out["models"]["B_word_lr"] = r
    np.save(DIR / "val_prob_word_lr.npy", p)
    print(f"B_word_lr C={chosen_wc} macroF1={r['macro_f1']:.4f} mAP={r['mAP']:.4f} ({time.time()-t:.1f}s)", flush=True)
    _save()

    # ---- char+word union (SGD; LR union was too slow on full data) ----
    Xtr_u = sp.hstack([Xtr_c, Xtr_w], format="csr")
    Xva_u = sp.hstack([Xva_c, Xva_w], format="csr")
    grid = {}
    for alpha in [3e-7, 3e-6, 1e-5]:
        clf = fit_ovr_sgd(Xtr_u[sub_tr], ytr[sub_tr], alpha=alpha)
        p = clf.predict_proba(Xva_u[sub_va]).astype(np.float32)
        r, _ = eval_scores(yva[sub_va], ys_va[sub_va], p, f"alpha={alpha:g}")
        grid[f"{alpha:g}"] = {"alpha": alpha, "macro_f1_sub": r["macro_f1"], "mAP_sub": r["mAP"]}
    chosen_ua = _choose(grid)
    out["grids"]["B_charword_sgd"] = {"grid": grid, "chosen": chosen_ua,
                                      "note": "LR union (liblinear) was too slow on 566k full train; SGD log-loss used"}
    t = time.time()
    p = fit_ovr_sgd(Xtr_u, ytr, alpha=float(chosen_ua)).predict_proba(Xva_u).astype(np.float32)
    r, _ = eval_scores(yva, ys_va, p, "B_charword_sgd")
    r["alpha"] = float(chosen_ua)
    r["fit_predict_s"] = round(time.time() - t, 1)
    out["models"]["B_charword_sgd"] = r
    np.save(DIR / "val_prob_charword_sgd.npy", p)
    print(f"B_charword_sgd a={chosen_ua} macroF1={r['macro_f1']:.4f} mAP={r['mAP']:.4f} ({time.time()-t:.1f}s)", flush=True)
    _save()
    del Xtr_u, Xva_u

    # ---- B_tfidf_svd128_xgb ----
    t = time.time()
    svd = TruncatedSVD(n_components=128, random_state=42, n_iter=3)
    Ztr = svd.fit_transform(Xtr_c).astype(np.float32)
    Zva = svd.transform(Xva_c).astype(np.float32)
    evr = float(svd.explained_variance_ratio_.sum())
    print(f"svd128 evr={evr:.3f} ({time.time()-t:.1f}s)", flush=True)
    t = time.time()
    p_svd = fit_xgb_multilabel(Ztr, ytr, Zva, n_estimators=100, max_depth=6)
    r_svd, _ = eval_scores(yva, ys_va, p_svd, "B_tfidf_svd128_xgb")
    r_svd["fit_predict_s"] = round(time.time() - t, 1)
    r_svd["svd_evr"] = round(evr, 4)
    r_svd["note"] = "char TF-IDF 50k -> TruncatedSVD(128) -> XGB OvR (n_est=100, depth=6, lr=0.1)"
    out["models"]["B_tfidf_svd128_xgb"] = r_svd
    np.save(DIR / "val_prob_svd128_xgb.npy", p_svd)
    print(f"B_tfidf_svd128_xgb macroF1={r_svd['macro_f1']:.4f} mAP={r_svd['mAP']:.4f} ({time.time()-t:.1f}s)", flush=True)
    _save()

    # ---- B_struct_xgb ----
    t = time.time()
    Str_feat, Sva_feat = structured_frame(dom_tr, dom_va)
    print(f"structured {Str_feat.shape} ({time.time()-t:.1f}s)", flush=True)
    t = time.time()
    p_str = fit_xgb_multilabel(Str_feat, ytr, Sva_feat, n_estimators=120, max_depth=6)
    r_str, _ = eval_scores(yva, ys_va, p_str, "B_struct_xgb")
    r_str["fit_predict_s"] = round(time.time() - t, 1)
    r_str["note"] = "length/dots/TLD one-hot top60/digits/hyphen/vowel/segments/token stats + XGB OvR (n_est=120, depth=6, lr=0.1)"
    out["models"]["B_struct_xgb"] = r_str
    np.save(DIR / "val_prob_struct_xgb.npy", p_str)
    print(f"B_struct_xgb macroF1={r_str['macro_f1']:.4f} mAP={r_str['mAP']:.4f} ({time.time()-t:.1f}s)", flush=True)
    _save()

    np.save(DIR / "val_y.npy", yva)
    np.save(DIR / "val_y_single.npy", ys_va)

    classic = ["B_maj", "B_char_lr", "B_word_lr", "B_charword_sgd",
               "B_char_sgd", "B_tfidf_svd128_xgb", "B_struct_xgb"]
    best = max(classic, key=lambda k: out["models"][k]["macro_f1"])
    out["strongest_classic_baseline"] = {
        "name": best,
        "selection_metric": "val macro-F1 @ per-class val-tuned thresholds (annex §4)",
        **{k: out["models"][best][k] for k in
           ("macro_f1", "micro_f1", "mAP", "macro_auc", "exact_match",
            "accuracy_argmax_all_rows", "accuracy_argmax_single_label_rows",
            "macro_f1_at_0.5")},
    }
    _save()
    print(f"\nSTRONGEST={best} macroF1={out['models'][best]['macro_f1']:.4f}")
    print(f"wrote {OUT} ({out['runtime_s']}s)")


if __name__ == "__main__":
    main()
