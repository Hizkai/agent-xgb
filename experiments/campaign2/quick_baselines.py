"""Cheap sanity baselines on sampled candidates (to judge headroom).

Only local caches / small range reads; writes results/campaign2/quick_baselines.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from experiments.campaign2.dataset_scout import HTTPRangeFile

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "campaign2"
OUT = ROOT / "results" / "campaign2" / "quick_baselines.json"


def _sgd_eval(Xtr, ytr, Xte, yte, metric="acc"):
    t = time.time()
    clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=30, random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    out = {
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
        "fit_predict_s": round(time.time() - t, 1),
    }
    if hasattr(clf, "predict_proba") and len(np.unique(ytr)) == 2:
        try:
            out["roc_auc"] = float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))
        except Exception:
            pass
    return out


def main():
    t_all = time.time()
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # --- Curlie: single-label subset (98.2%); domain -> top-level category ---
    c = pd.read_parquet(CACHE / "curlie_test.parquet")
    c = c[c["labels"].apply(len) == 1].copy()
    c["y"] = [int(x[0]) for x in c["labels"]]
    ctr, cte = train_test_split(c, test_size=0.25, random_state=42, stratify=c["y"])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), max_features=40000, min_df=3)
    Xtr = vec.fit_transform(ctr["domain"])
    Xte = vec.transform(cte["domain"])
    maj = float((ctr["y"].value_counts(normalize=True).iloc[0]))
    out["curlie_single_label_proxy"] = {
        "rows_single_label": int(len(c)),
        "train_test": [int(len(ctr)), int(len(cte))],
        "majority_baseline": round(maj, 3),
        "tfidf_char_sgd": _sgd_eval(Xtr, ctr["y"].to_numpy(), Xte, cte["y"].to_numpy()),
        "note": "proxy: single-label rows only (98.2%); TF-IDF char 2-5 + SGD log-loss; not a multi-label benchmark number",
    }
    print("curlie baseline", out["curlie_single_label_proxy"], flush=True)

    # --- Banking77: text -> 77 intents ---
    btr = pd.read_parquet(CACHE / "banking77_train.parquet")
    bte = pd.read_parquet(CACHE / "banking77_test.parquet")
    from sklearn.pipeline import FeatureUnion
    vec = FeatureUnion(
        [
            ("w", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2)),
            ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30000, min_df=3)),
        ]
    )
    Xtr = vec.fit_transform(btr["text"])
    Xte = vec.transform(bte["text"])
    maj = float(btr["label"].value_counts(normalize=True).iloc[0])
    out["banking77"] = {
        "rows_train_test": [int(len(btr)), int(len(bte))],
        "majority_baseline": round(maj, 4),
        "tfidf_sgd": _sgd_eval(Xtr, btr["label"].to_numpy(), Xte, bte["label"].to_numpy()),
    }
    print("banking77 baseline", out["banking77"], flush=True)

    # --- DBpedia14: test split split 70/30 for a quick estimate ---
    d = pd.read_parquet(CACHE / "dbpedia14_test.parquet")
    dtr, dte = train_test_split(d, test_size=0.3, random_state=42, stratify=d["label"])
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=3)
    Xtr = vec.fit_transform((dtr["title"].fillna("") + " " + dtr["content"].fillna("")))
    Xte = vec.transform((dte["title"].fillna("") + " " + dte["content"].fillna("")))
    maj = float(dtr["label"].value_counts(normalize=True).iloc[0])
    out["dbpedia14_test_split"] = {
        "rows_train_test": [int(len(dtr)), int(len(dte))],
        "majority_baseline": round(maj, 3),
        "tfidf_word_sgd": _sgd_eval(Xtr, dtr["label"].to_numpy(), Xte, dte["label"].to_numpy()),
        "note": "split within test split only (70k -> 49k/21k); quick difficulty probe, not official split",
    }
    print("dbpedia14 baseline", out["dbpedia14_test_split"], flush=True)

    # --- PhiUSIIL: URL-only char TF-IDF quick probe (full url+label via range) ---
    ph_cache = CACHE / "phiusiil_urls.parquet"
    if not ph_cache.exists():
        url = "https://hf-mirror.com/datasets/it4lia/PhiUSIIL_cleaned/resolve/main/phiusiil_clean_metadata.parquet"
        f = HTTPRangeFile(url)
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["label_str", "phiusiil_url"])
        tbl.to_pandas().to_parquet(ph_cache)
    ph = pd.read_parquet(ph_cache)
    ph["y"] = (ph["label_str"] == "phishing").astype(int)
    ptr, pte = train_test_split(ph, test_size=0.25, random_state=42, stratify=ph["y"])
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=40000, min_df=3)
    Xtr = vec.fit_transform(ptr["phiusiil_url"])
    Xte = vec.transform(pte["phiusiil_url"])
    out["phiusiil_url_only_probe"] = {
        "rows": [int(len(ptr)), int(len(pte))],
        "positive_rate": float(ph["y"].mean()),
        "majority_baseline": round(float(1 - ph["y"].mean()), 3),
        "tfidf_char_sgd": _sgd_eval(Xtr, ptr["y"].to_numpy(), Xte, pte["y"].to_numpy()),
        "note": "URL string only (no 54 handcrafted features); indicative only; full feature baseline expected higher",
    }
    print("phiusiil baseline", out["phiusiil_url_only_probe"], flush=True)

    # --- Civil Comments: read ~12 small row groups from test parquet via range ---
    cc_cache = CACHE / "civil_comments_sample.parquet"
    if not cc_cache.exists():
        url = "https://hf-mirror.com/datasets/google/civil_comments/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
        f = HTTPRangeFile(url)
        pf = pq.ParquetFile(f)
        cols = ["text", "toxicity", "severe_toxicity", "obscene", "threat", "insult",
                "identity_attack", "sexual_explicit"]
        chunks = []
        for i, b in enumerate(pf.iter_batches(batch_size=2048, columns=cols)):
            chunks.append(b.to_pandas())
            if i >= 5:
                break
        pd.concat(chunks, ignore_index=True).to_parquet(cc_cache)
    cc = pd.read_parquet(cc_cache)
    y = (cc["toxicity"] >= 0.5).astype(int).to_numpy()
    ctr, cte = train_test_split(cc, test_size=0.25, random_state=42, stratify=y)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=3)
    Xtr = vec.fit_transform(ctr["text"])
    Xte = vec.transform(cte["text"])
    ytr = (ctr["toxicity"] >= 0.5).astype(int).to_numpy()
    yte = (cte["toxicity"] >= 0.5).astype(int).to_numpy()
    out["civil_comments_toxicity_probe"] = {
        "rows_train_test": [int(len(ctr)), int(len(cte))],
        "positive_rate": round(float(y.mean()), 4),
        "majority_baseline_acc": round(float(1 - y.mean()), 3),
        "tfidf_word_sgd": _sgd_eval(Xtr, ytr, Xte, yte),
        "note": "test split sample (~12k rows, first 6 row groups); toxicity>=0.5 binary; quick difficulty probe",
    }
    print("civil comments baseline", out["civil_comments_toxicity_probe"], flush=True)

    out["runtime_s"] = round(time.time() - t_all, 1)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {OUT} ({out['runtime_s']}s)")


if __name__ == "__main__":
    main()
