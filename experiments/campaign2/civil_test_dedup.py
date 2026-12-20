"""Label-free pre-read test dedup for Civil Comments (DECISIONS_T2 §2.2 / annex B §1).

Builds the pre-registered test-side exact-dedup artifacts BEFORE any test label is
read: normalize test texts (NFKC + lowercase + collapse whitespace), compare with
normalized train200k texts, keep train-priority (remove test rows matching train200k),
and register SHA-256 hashes of the raw test parquet and the label-free dedup artifacts.

Only the `text` column is read here; no test label column is touched.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.campaign2 import civil_data as cd  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402

DIR = cd.DIR
RAW_TEST = DIR / "test-00000-of-00001.parquet"
TRAIN = DIR / "train200k.parquet"
MASK = DIR / "test_dedup_keep_mask.npy"
ROW_INDEX = DIR / "test_dedup_row_index.npy"
DEDUP_TEXT = DIR / "test_dedup_text.parquet"
META = ROOT / "results" / "campaign2" / "civil_test_dedup.json"
RAW_TEST_SHA_LOCKED = "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08"


def _digest(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=12).digest()


def build() -> dict:
    t0 = time.time()
    raw_sha = ch.sha256_file(RAW_TEST)
    if raw_sha != RAW_TEST_SHA_LOCKED:
        raise ValueError(f"raw test sha {raw_sha} != locked {RAW_TEST_SHA_LOCKED}")
    test_text = pd.read_parquet(RAW_TEST, columns=["text"])["text"].astype(str).to_numpy()
    train_text = pd.read_parquet(TRAIN, columns=["text"])["text"].astype(str).to_numpy()
    if len(test_text) != 97320:
        raise ValueError(f"unexpected test rows {len(test_text)}")
    train_digests = {_digest(cd.normalize_text(t)) for t in train_text}
    train_unique = len(train_digests)
    test_digests = [_digest(cd.normalize_text(t)) for t in test_text]
    in_train = np.array([d in train_digests for d in test_digests], dtype=bool)
    keep = ~in_train
    rows = len(test_text)
    removed = int(in_train.sum())
    kept = int(keep.sum())
    removed_unique_test_texts = len({d for d, r in zip(test_digests, in_train) if r})
    kept_unique_texts = len({d for d, k in zip(test_digests, keep) if k})
    np.save(MASK, keep)
    idx = np.flatnonzero(keep).astype(np.int64)
    np.save(ROW_INDEX, idx)
    pd.DataFrame({"text": test_text[keep]}).to_parquet(DEDUP_TEXT, index=False)
    meta = {
        "schema": "campaign2.civil.test_dedup.v1",
        "created_utc": ch.now_utc(),
        "basis": "DECISIONS_T2 §2.2 (annex-civil-v1.1) + annex B §1: label-free pre-read test exact dedup; train priority; removal unconditional (>0.1% or not)",
        "normalization": "NFKC + lowercase + collapse whitespace; blake2b-96 digests",
        "inputs": {
            "raw_test_file": "test-00000-of-00001.parquet",
            "raw_test_sha256": raw_sha,
            "raw_test_bytes": int(RAW_TEST.stat().st_size),
            "train200k_sha256": ch.sha256_file(TRAIN),
            "train_rows": int(len(train_text)),
            "train_unique_normalized_texts": int(train_unique),
        },
        "result": {
            "test_rows_raw": int(rows),
            "test_rows_removed_matching_train200k": removed,
            "test_removed_rate": round(float(removed / rows), 6),
            "test_rows_after_dedup": kept,
            "test_removed_unique_normalized_texts": int(removed_unique_test_texts),
            "test_kept_unique_normalized_texts": int(kept_unique_texts),
            "within_test_duplicate_rows": int(rows - len(set(test_digests))),
            "labels_read": False,
            "note": "only the text column was read; no label column touched before the ledger-gated read",
        },
        "artifacts": {
            "keep_mask": {"path": ".cache/campaign2/civil_comments/test_dedup_keep_mask.npy",
                          "sha256": ch.sha256_file(MASK), "dtype": "bool", "shape": [rows]},
            "row_index": {"path": ".cache/campaign2/civil_comments/test_dedup_row_index.npy",
                          "sha256": ch.sha256_file(ROW_INDEX), "dtype": "int64", "shape": [kept]},
            "dedup_text_parquet": {"path": ".cache/campaign2/civil_comments/test_dedup_text.parquet",
                                   "sha256": ch.sha256_file(DEDUP_TEXT), "rows": kept,
                                   "columns": ["text"]},
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    tmp = META.with_suffix(".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(META)
    return meta


if __name__ == "__main__":
    m = build()
    print(json.dumps(m["result"], indent=1))
    print(json.dumps(m["artifacts"], indent=1))
