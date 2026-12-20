"""Civil Comments data preparation and degradation audit (C2 Phase-2 R3).

Downloads the validation split and train shard 0 from google/civil_comments via
hf-mirror, builds the pre-registered 200k stratified (seed 42) discovery sample,
and writes an aggregate-only audit. The test split is neither downloaded nor
read; it remains pristine for the single confirmation read.

Usage:
    uv run python -m experiments.campaign2.civil_data
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import time
import unicodedata
import urllib.request
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / ".cache" / "campaign2" / "civil_comments"
OUT = ROOT / "results" / "campaign2" / "civil_audit.json"

BASE_URL = "https://hf-mirror.com/datasets/google/civil_comments/resolve/main/data"
FILES = {
    "train0": ("train-00000-of-00002.parquet", 902437, 193527147),
    "validation": ("validation-00000-of-00001.parquet", 97320, 20955569),
}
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
SEED = 42
TRAIN_SAMPLE_N = 200000
CHUNK_BYTES = 4 * 1024 * 1024
DOWNLOAD_THREADS = 8
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) research-audit"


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


def _head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def _download_chunk(url: str, start: int, end: int, dest: Path, retries: int = 8) -> None:
    """Resumable range download into a chunk file."""
    want = end - start + 1
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    have = tmp.stat().st_size if tmp.exists() else 0
    if have > want:
        tmp.unlink()
        have = 0
    last = None
    attempt = 0
    with open(tmp, "ab") as f:
        while have < want:
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Range": f"bytes={start + have}-{end}",
                    },
                )
                with urllib.request.urlopen(req, timeout=180) as r:
                    while have < want:
                        block = r.read(min(512 * 1024, want - have))
                        if not block:
                            break
                        f.write(block)
                        have += len(block)
                if have < want:
                    raise IOError(f"short read: have {have}/{want}")
            except http.client.IncompleteRead as exc:
                if exc.partial:
                    f.write(exc.partial)
                    have += len(exc.partial)
                last = exc
                attempt += 1
                if attempt > retries:
                    raise RuntimeError(f"chunk failed {start}-{end}: {last!r}") from exc
                time.sleep(2 + min(attempt, 6))
            except Exception as exc:  # noqa: BLE001
                last = exc
                attempt += 1
                if attempt > retries:
                    raise RuntimeError(f"chunk failed {start}-{end}: {last!r}") from exc
                time.sleep(2 + min(attempt, 6))
    if tmp.stat().st_size != want:
        raise IOError(f"chunk size mismatch {tmp.stat().st_size} != {want}")
    os.replace(tmp, dest)


def download_parallel(url: str, path: Path, size: int) -> None:
    """Download one file with parallel HTTP ranges; verify exact final size."""
    if path.exists() and path.stat().st_size == size:
        print(f"cached {path.name} ({size:,} bytes)", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk_dir = path.parent / f".{path.name}.chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for idx, a in enumerate(range(0, size, CHUNK_BYTES)):
        b = min(a + CHUNK_BYTES - 1, size - 1)
        tasks.append((idx, a, b, chunk_dir / f"chunk_{idx:04d}"))
    done = 0
    t0 = time.time()
    print(
        f"downloading {path.name} ({size:,} bytes, {len(tasks)} resumable chunks, "
        f"{DOWNLOAD_THREADS} threads)",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as ex:
        futures = {
            ex.submit(_download_chunk, url, a, b, cdest): (idx, a, b, cdest)
            for idx, a, b, cdest in tasks
        }
        for fut in as_completed(futures):
            _, a, b, _ = futures[fut]
            fut.result()
            done += b - a + 1
            if done == size or done // (32 * 1024 * 1024) != (done - (b - a + 1)) // (32 * 1024 * 1024):
                mb = done / (1024 * 1024)
                print(f"  {path.name}: {mb:.1f}/{size / 1024 / 1024:.1f} MiB "
                      f"({time.time() - t0:.1f}s)", flush=True)
    part = path.with_suffix(path.suffix + ".part")
    with open(part, "wb") as out:
        for _, _, _, cdest in tasks:
            with open(cdest, "rb") as src:
                shutil.copyfileobj(src, out, length=4 * 1024 * 1024)
    if part.stat().st_size != size:
        raise IOError(f"size mismatch after download: {part.stat().st_size} != {size}")
    os.replace(part, path)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    print(f"downloaded {path.name} in {time.time() - t0:.1f}s", flush=True)


def ensure_downloads() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    for key, (filename, expected_rows, expected_bytes) in FILES.items():
        del expected_rows
        path = DIR / filename
        if path.exists() and path.stat().st_size == expected_bytes:
            print(f"cached {path.name} ({expected_bytes:,} bytes)", flush=True)
            continue
        url = f"{BASE_URL}/{filename}"
        download_parallel(url, path, expected_bytes)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", s).strip()


def _primary_codes(df: pd.DataFrame) -> np.ndarray:
    codes = np.zeros(len(df), dtype=np.int8)
    for j, col in enumerate(PRIMARY):
        codes |= ((df[col].to_numpy() >= 0.5).astype(np.int8) << j)
    return codes


def stratified_sample_indices(codes: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    """Proportional stratified sample over the 16 primary-label patterns."""
    n_total = len(codes)
    counts = np.bincount(codes, minlength=16)
    exact = counts.astype(np.float64) * n / n_total
    alloc = np.floor(exact).astype(np.int64)
    alloc = np.minimum(alloc, counts)
    rem = n - int(alloc.sum())
    frac = exact - np.floor(exact)
    order = sorted(range(16), key=lambda k: (-frac[k], k))
    for k in order:
        if rem <= 0:
            break
        if alloc[k] < counts[k]:
            alloc[k] += 1
            rem -= 1
    if rem:
        for k in range(16):
            take = min(rem, int(counts[k] - alloc[k]))
            alloc[k] += take
            rem -= take
            if rem == 0:
                break
    assert int(alloc.sum()) == n and np.all(alloc <= counts)
    rng = np.random.default_rng(seed)
    chosen = []
    for k in range(16):
        idx = np.flatnonzero(codes == k)
        if alloc[k]:
            chosen.append(rng.choice(idx, size=int(alloc[k]), replace=False))
    return np.sort(np.concatenate(chosen))


def label_summary(df: pd.DataFrame) -> dict:
    out = {
        "rows": int(len(df)),
        "missing": {c: int(df[c].isna().sum()) for c in LABELS},
        "positives": {},
        "positive_rates": {},
        "mean_float": {},
        "soft_positive_counts_0_to_0.5": {},
    }
    y = np.zeros((len(df), len(LABELS)), dtype=np.int8)
    for j, c in enumerate(LABELS):
        v = df[c].to_numpy(dtype=np.float64)
        y[:, j] = (v >= 0.5).astype(np.int8)
        out["positives"][c] = int(y[:, j].sum())
        out["positive_rates"][c] = round(float(y[:, j].mean()), 6)
        out["mean_float"][c] = round(float(np.nanmean(v)), 6)
        out["soft_positive_counts_0_to_0.5"][c] = int(((v > 0) & (v < 0.5)).sum())
    n_pos = y.sum(axis=1)
    n_primary = y[:, [LABELS.index(c) for c in PRIMARY]].sum(axis=1)
    out["labels_per_row"] = {str(int(k)): int(v) for k, v in sorted(Counter(n_pos.tolist()).items())}
    out["rows_with_any_label"] = int((n_pos > 0).sum())
    out["rows_with_any_label_share"] = round(float((n_pos > 0).mean()), 6)
    out["rows_with_any_primary_label"] = int((n_primary > 0).sum())
    out["rows_with_any_primary_label_share"] = round(float((n_primary > 0).mean()), 6)
    out["multi_primary_label_rows"] = int((n_primary > 1).sum())
    out["primary_labels_per_row"] = {
        str(int(k)): int(v) for k, v in sorted(Counter(n_primary.tolist()).items())
    }
    out["float_unique_counts"] = {
        c: int(df[c].nunique(dropna=True)) for c in LABELS
    }
    # All Civil Comments targets are annotator-fraction proportions.
    vals = np.concatenate([df[c].dropna().to_numpy() for c in LABELS])
    uv, uc = np.unique(np.round(vals, 4), return_counts=True)
    order = np.argsort(-uc)[:15]
    out["top_float_values"] = [
        {"value": float(uv[i]), "count": int(uc[i])} for i in order
    ]
    return out


def text_summary(df: pd.DataFrame) -> dict:
    texts = df["text"].astype("string")
    lengths = texts.str.len().astype("Int64").to_numpy(dtype=np.float64, na_value=np.nan)
    n_words = texts.str.count(r"\b\w+\b").astype("Int64").to_numpy(dtype=np.float64, na_value=np.nan)
    return {
        "null_text": int(texts.isna().sum()),
        "empty_text": int((texts == "").sum()),
        "whitespace_only": int(texts.str.strip().eq("").sum()),
        "char_len_min": int(np.nanmin(lengths)),
        "char_len_p01": float(np.nanquantile(lengths, 0.01)),
        "char_len_p50": float(np.nanquantile(lengths, 0.50)),
        "char_len_p99": float(np.nanquantile(lengths, 0.99)),
        "char_len_max": int(np.nanmax(lengths)),
        "word_len_p50": float(np.nanquantile(n_words, 0.50)),
        "word_len_p99": float(np.nanquantile(n_words, 0.99)),
        "contains_url": int(texts.str.contains(r"https?://|www\.", case=False, regex=True).sum()),
        "contains_link_markdown": int(texts.str.contains(r"\[[^\]]+\]\([^)]+\)", regex=True).sum()),
    }


def exact_duplicate_audit(tr_norm, va_norm, tr_raw, va_raw) -> dict:
    tr_nc = Counter(tr_norm)
    va_nc = Counter(va_norm)
    shared = set(tr_nc) & set(va_nc)
    tr_rc = Counter(tr_raw)
    va_rc = Counter(va_raw)
    raw_shared = set(tr_rc) & set(va_rc)
    dup_va_rows = sum(va_nc[k] for k in shared)
    dup_va_unique = len(shared)
    dup_tr_rows = sum(tr_nc[k] for k in shared)
    raw_dup_va_rows = sum(va_rc[k] for k in raw_shared)
    raw_dup_tr_rows = sum(tr_rc[k] for k in raw_shared)
    return {
        "train_rows": int(len(tr_norm)),
        "val_rows": int(len(va_norm)),
        "raw_within_train_duplicate_rows": int(len(tr_raw) - len(set(tr_raw))),
        "raw_within_val_duplicate_rows": int(len(va_raw) - len(set(va_raw))),
        "raw_cross_split_shared_unique": int(len(raw_shared)),
        "raw_cross_split_train_rows": int(raw_dup_tr_rows),
        "raw_cross_split_val_rows": int(raw_dup_va_rows),
        "raw_cross_split_val_share": round(raw_dup_va_rows / len(va_norm), 6),
        "normalized_within_train_duplicate_rows": int(len(tr_norm) - len(tr_nc)),
        "normalized_within_val_duplicate_rows": int(len(va_norm) - len(va_nc)),
        "normalized_cross_split_shared_unique": int(dup_va_unique),
        "normalized_cross_split_train_rows": int(dup_tr_rows),
        "normalized_cross_split_val_rows": int(dup_va_rows),
        "normalized_cross_split_val_share": round(dup_va_rows / len(va_norm), 6),
        "normalized_cross_split_train_share": round(dup_tr_rows / len(tr_norm), 6),
        "cross_split_threshold_0.1pct_triggered": bool(dup_va_rows / len(va_norm) > 0.001),
    }


def _shingles(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9']+", normalize_text(text))
    if len(words) < 4:
        return set(words)
    return {" ".join(words[i:i + 4]) for i in range(len(words) - 3)}


def _minhash_sig(sh: set[str], A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if not sh:
        return np.zeros(len(A), dtype=np.uint32)
    h = np.fromiter((zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF for s in sh),
                    dtype=np.uint64, count=len(sh))
    vals = ((h[:, None] * A[None, :] + B[None, :]) & 0xFFFFFFFF).min(axis=0)
    return vals.astype(np.uint32)


def near_duplicate_audit(tr_texts: pd.Series, va_texts: pd.Series) -> dict:
    """Cross-split near-duplicate audit using 4-word shingles + MinHash LSH.

    Candidate pairs share at least one of 6 bands (4 hashes/band; 24 hashes).
    A pair is called near-duplicate when Jaccard >= 0.80 (at least 5 shingles)
    or containment >= 0.90 (shorter text >= 8 shingles).
    """
    t0 = time.time()
    rng = np.random.default_rng(20261220)
    A = rng.integers(1, 2**31 - 1, size=24, dtype=np.uint64)
    B = rng.integers(0, 2**32 - 1, size=24, dtype=np.uint64)
    tr_sets = [_shingles(t) for t in tr_texts]
    va_sets = [_shingles(t) for t in va_texts]
    tr_sigs = np.vstack([_minhash_sig(s, A, B) for s in tr_sets])
    va_sigs = np.vstack([_minhash_sig(s, A, B) for s in va_sets])

    buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(6)]
    for i, sig in enumerate(tr_sigs):
        for band in range(6):
            key = sig[band * 4:(band + 1) * 4].tobytes()
            buckets[band][key].append(i)

    candidate_pairs: set[tuple[int, int]] = set()
    for vi, sig in enumerate(va_sigs):
        for band in range(6):
            key = sig[band * 4:(band + 1) * 4].tobytes()
            for ti in buckets[band].get(key, ()):
                candidate_pairs.add((ti, vi))

    jaccard_hits = 0
    containment_hits = 0
    same_len_bucket = 0
    hit_val_ids: set[int] = set()
    hit_train_ids: set[int] = set()
    max_jaccard = 0.0
    max_containment = 0.0
    for ti, vi in candidate_pairs:
        a, b = tr_sets[ti], va_sets[vi]
        if not a or not b:
            continue
        inter = len(a & b)
        union = len(a) + len(b) - inter
        jac = inter / union if union else 0.0
        cont = inter / min(len(a), len(b))
        if jac > max_jaccard:
            max_jaccard = jac
        if cont > max_containment:
            max_containment = cont
        is_jaccard = bool(inter and jac >= 0.80 and min(len(a), len(b)) >= 5)
        is_containment = bool(inter and cont >= 0.90 and min(len(a), len(b)) >= 8)
        if is_jaccard:
            jaccard_hits += 1
        if is_containment:
            containment_hits += 1
        if is_jaccard or is_containment:
            same_len_bucket += 1
            hit_val_ids.add(vi)
            hit_train_ids.add(ti)
    return {
        "method": "4-word shingles; 24-hash MinHash; 6 bands x 4; exact Jaccard/containment on candidates",
        "thresholds": {"jaccard": 0.80, "containment": 0.90, "min_shingles_jaccard": 5, "min_shingles_containment": 8},
        "train_rows": int(len(tr_sets)),
        "val_rows": int(len(va_sets)),
        "candidate_pairs": int(len(candidate_pairs)),
        "jaccard_hits": int(jaccard_hits),
        "containment_hits": int(containment_hits),
        "near_duplicate_pairs_union": int(same_len_bucket),
        "near_duplicate_unique_val_rows": int(len(hit_val_ids)),
        "near_duplicate_unique_train_rows": int(len(hit_train_ids)),
        "max_jaccard_among_candidates": round(float(max_jaccard), 6),
        "max_containment_among_candidates": round(float(max_containment), 6),
        "near_duplicate_val_share": round(len(hit_val_ids) / len(va_sets), 6),
        "runtime_s": round(time.time() - t0, 1),
    }


def shortcut_probes(df: pd.DataFrame) -> dict:
    y = (df["toxicity"].to_numpy() >= 0.5).astype(np.int8)
    texts = df["text"].fillna("").astype(str)
    lengths = texts.str.len().to_numpy(dtype=np.float64)
    upper = texts.map(lambda s: sum(ch.isupper() for ch in s) / max(len(s), 1)).to_numpy()
    exclam = texts.str.count(r"!").to_numpy(dtype=np.float64)
    out = {}
    for name, x in (("char_length", lengths), ("uppercase_ratio", upper),
                    ("exclamation_count", exclam)):
        try:
            out[f"{name}_auc_toxicity"] = round(float(roc_auc_score(y, x)), 6)
        except ValueError:
            out[f"{name}_auc_toxicity"] = None
    return out


def add_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in LABELS:
        out[c] = out[c].astype("float32")
        out[f"y_{c}"] = (out[c].to_numpy() >= 0.5).astype("int8")
    return out


def main() -> None:
    t_all = time.time()
    ensure_downloads()
    if "--download-only" in sys.argv:
        print("download complete; exiting due to --download-only", flush=True)
        return
    train_path = DIR / FILES["train0"][0]
    val_path = DIR / FILES["validation"][0]

    tr = pd.read_parquet(train_path)
    va = pd.read_parquet(val_path)
    expected_cols = ["text"] + LABELS
    assert list(tr.columns) == expected_cols, tr.columns.tolist()
    assert list(va.columns) == expected_cols, va.columns.tolist()
    assert len(tr) == FILES["train0"][1], len(tr)
    assert len(va) == FILES["validation"][1], len(va)
    print(f"loaded train shard0={len(tr):,}, validation={len(va):,}", flush=True)

    codes = _primary_codes(tr)
    idx = stratified_sample_indices(codes, TRAIN_SAMPLE_N, seed=SEED)
    tr_s = tr.iloc[idx].reset_index(drop=True)
    tr_s["split"] = "train"
    va_s = va.copy()
    va_s["split"] = "validation"

    tr_s = add_binary_columns(tr_s)
    va_s = add_binary_columns(va_s)
    tr_s.to_parquet(DIR / "train200k.parquet", index=False)
    va_s.to_parquet(DIR / "validation.parquet", index=False)
    print(f"wrote unified train200k and validation parquet ({time.time() - t_all:.1f}s)", flush=True)

    tr_norm = [normalize_text(t) for t in tr_s["text"]]
    va_norm = [normalize_text(t) for t in va_s["text"]]
    tr_raw = [str(t) for t in tr_s["text"]]
    va_raw = [str(t) for t in va_s["text"]]

    print("running exact-duplicate audit...", flush=True)
    exact_audit = exact_duplicate_audit(tr_norm, va_norm, tr_raw, va_raw)
    tr_norm_set = set(tr_norm)
    keep_mask = ~pd.Series(va_norm, index=va_s.index).isin(tr_norm_set)
    va_dedup = va_s.loc[keep_mask].reset_index(drop=True)
    dedup_path = DIR / "validation_dedup.parquet"
    va_dedup.to_parquet(dedup_path, index=False)
    removed_val_rows = int(len(va_s) - len(va_dedup))
    print(
        f"pre-registered dedup: removed {removed_val_rows:,} val rows "
        f"({removed_val_rows / len(va_s):.4%}); dedup val={len(va_dedup):,}",
        flush=True,
    )
    print("running MinHash near-duplicate audit (raw validation)...", flush=True)
    near_audit_raw = near_duplicate_audit(tr_s["text"], va_s["text"])
    print("running MinHash near-duplicate audit (dedup validation)...", flush=True)
    near_audit_dedup = near_duplicate_audit(tr_s["text"], va_dedup["text"])

    file_meta = {}
    for key, (filename, _, _) in FILES.items():
        p = DIR / filename
        file_meta[key] = {
            "file": filename,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(FILES[key][1]),
        }

    audit = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "https://huggingface.co/datasets/google/civil_comments",
        "mirror": BASE_URL,
        "license": "CC0-1.0",
        "schema": {
            "actual_columns": expected_cols,
            "n_targets": len(LABELS),
            "targets": LABELS,
            "expected_discrepancy": "Task brief says 8 float labels; frozen HF data card and downloaded schema have 7 targets + text.",
            "binary_rule": "label >= 0.5 -> positive (pre-registered)",
        },
        "download": {
            "files": file_meta,
            "train_shards_downloaded": 1,
            "train_shards_total": 2,
            "downloaded_rows_total": int(len(tr) + len(va)),
            "downloaded_bytes_total": int(sum(m["bytes"] for m in file_meta.values())),
            "test_downloaded": False,
            "test_labels_read": False,
            "test_note": "Native test split is reserved for the single confirmation read and was not downloaded or read.",
        },
        "discovery_train_sample": {
            "n": int(len(tr_s)),
            "seed": SEED,
            "sampling": "proportional stratified without replacement over 16 patterns of the 4 primary binary targets",
            "source_pool": "native train shard 0 (902,437 rows; 50% of native train)",
            "sampling_fraction_within_shard": round(len(tr_s) / len(tr), 6),
        },
        "labels": {
            "train_shard0_full": label_summary(tr),
            "train200k": label_summary(tr_s),
            "validation": label_summary(va_s),
            "validation_dedup": label_summary(va_dedup),
        },
        "text": {
            "train200k": text_summary(tr_s),
            "validation": text_summary(va_s),
            "validation_dedup": text_summary(va_dedup),
        },
        "duplicates": {
            "deduplication": {
                "triggered": bool(exact_audit["cross_split_threshold_0.1pct_triggered"]),
                "rule": "train priority; remove validation rows whose normalized text occurs in train200k",
                "normalized_rule": "NFKC + lowercase + collapse whitespace",
                "removed_val_rows": removed_val_rows,
                "removed_val_share": round(removed_val_rows / len(va_s), 6),
                "validation_rows_after": int(len(va_dedup)),
                "artifact": "validation_dedup.parquet",
                "artifact_bytes": int(dedup_path.stat().st_size),
                "artifact_sha256": sha256_file(dedup_path),
                "scope_note": "Checked against the 200k discovery sample; confirmation fitting on full train must repeat exact dedup against full train.",
            },
            "exact": exact_audit,
            "near_cross_split_raw_validation": near_audit_raw,
            "near_cross_split_dedup_validation": near_audit_dedup,
            "policy": "Annex B: cross-split exact duplicates > 0.1% triggers train-priority deduplication; exact rate checked first.",
        },
        "shortcut_probes": {
            "train200k": shortcut_probes(tr_s),
            "validation": shortcut_probes(va_s),
            "validation_dedup": shortcut_probes(va_dedup),
        },
        "notes": [
            "Only aggregate counts/statistics are written; no raw comments are copied into the audit or report.",
            "Train sample is drawn from shard 0 only because the mirror is rate/bandwidth limited; disclosed for C1/C4.",
            "Text targets are crowd-annotator fractions; >=0.5 binarization is the pre-registered convention.",
            "No user/author ID exists, so entity-level overlap is unobservable; row-level exact and near-duplicate audits are the fallback.",
        ],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(_j(audit), indent=2, ensure_ascii=False))
    print(f"wrote {OUT}", flush=True)
    print(f"exact cross-split val share={exact_audit['normalized_cross_split_val_share']:.6f}; "
          f"near-dup raw={near_audit_raw['near_duplicate_val_share']:.6f}; "
          f"near-dup dedup={near_audit_dedup['near_duplicate_val_share']:.6f}",
          flush=True)
    print(f"done in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
