"""Civil Comments pristine-test confirmation executor (Phase 2 Round 4, C4).

Confirmed design (freeze v1.1, after DECISIONS_T2):
  * fit domain = train200k (annex-civil-v1.1 scope exemption, commit 248a15b);
  * pre-read label-free test dedup vs train200k (NFKC+lowercase+collapse exact;
    train priority; removal unconditional) -> 768 rows removed, 96,552 rows kept;
  * test labels parsed ONCE, after the ledger append;
  * frozen thresholds only; B=5000, seed 20261220, paired shared resamples.

Stages
  --dry-run : validate freeze + fingerprints + ledger budget + dedup registry,
              verify exact reproduction of base / candidate / lexical / placebo /
              B_emb pipelines on validation, smoke-test the paired-bootstrap
              engine.  Does NOT parse test labels (only bytes-level hash check
              was registered pre-freeze), does NOT append the ledger, does NOT
              write results.  Writes only cache marker `dry_run_ok.json`.
  --execute : append ledger entry FIRST (dataset="civil", read_index=1,
              budget_max=1), then parse the test parquet once; compute test
              predictions (base, candidate seeds 42/43/44, C4 lexical control,
              placebo seeds 42/43/44, B_emb reference line); run B=5000 paired
              bootstrap vs frozen base; evaluate P1/P3/P4 mechanically; write
              `results/campaign2/civil_test_confirm.json`.
              Checkpointed: manifest + per-model probability arrays + per-
              comparison eval JSON; a rerun after a crash resumes without
              re-reading test or re-appending the ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agentxgb import BOOTSTRAP_SEED, evaluation as ev  # noqa: E402
from experiments.campaign2 import civil_data as cd  # noqa: E402
from experiments.campaign2 import civil_method_freeze as cmf  # noqa: E402
from experiments.campaign2 import civil_oof  # noqa: E402
from experiments.campaign2 import civil_residual_exp as cx  # noqa: E402
from experiments.campaign2 import civil_semantic as cs  # noqa: E402
from experiments.campaign2 import curlie_harness as ch  # noqa: E402
from experiments.campaign2 import curlie_residual_exp as rx  # noqa: E402
from experiments.campaign2.harness import to_jsonable  # noqa: E402

CACHE = cx.CACHE
STATE_DIR = ROOT / ".cache" / "campaign2" / "civil_test_confirm"
FREEZE_PATH = cmf.FREEZE_PATH
LEDGER_PATH = ROOT / "results" / "campaign2" / "civil_test_ledger.jsonl"
RESULT_PATH = ROOT / "results" / "campaign2" / "civil_test_confirm.json"
TEST_FILE = CACHE / cmf.TEST_FILE_NAME
DEDUP_META = cmf.DEDUP_META
DEDUP_MASK = cmf.DEDUP_MASK
DEDUP_ROW_INDEX = cmf.DEDUP_ROW_INDEX
DEDUP_TEXT = cmf.DEDUP_TEXT
DRY_RUN_MARKER = STATE_DIR / "dry_run_ok.json"
MANIFEST = STATE_DIR / "manifest.json"
EVAL_DIR = STATE_DIR / "eval"
PRIMARY = cx.PRIMARY
PRIMARY_IDX = cx.PRIMARY_IDX
LABELS = cx.LABELS
SEED = cx.SEED
B_BOOT = 5000
BOOT_SEED = BOOTSTRAP_SEED
BUFFER_MINUTES = 60
MIN_EFFECT = 0.01
GUARD_FLOOR = -0.01
ALL_METRICS = list(ev.MULTILABEL_METRICS)
TOX_METRICS = ["mAP", "macro_f1", "macro_auc"]
FAST_METRICS = ["macro_f1", "micro_f1"]

LENGTH_TRIM_QUANTILE = 0.99


class ConfirmError(Exception):
    """Confirmation gate / integrity error (do not retry blindly)."""


class LedgerError(ConfirmError):
    """Test-read ledger over budget / malformed."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------
# ledger
# --------------------------------------------------------------------------
def read_ledger(path: Path = LEDGER_PATH) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{path}:{i}: malformed ledger line: {exc}") from exc
        if not isinstance(entry, dict):
            raise LedgerError(f"{path}:{i}: ledger entry must be a JSON object")
        out.append(entry)
    return out


def civil_ledger_entries(path: Path = LEDGER_PATH) -> list[dict]:
    return [e for e in read_ledger(path) if e.get("dataset") in ("civil", "civil_comments")]


def append_ledger_entry(entry: dict, path: Path = LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(to_jsonable(entry), ensure_ascii=False, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------
# train / val / dedup assets (no test labels here)
# --------------------------------------------------------------------------
def load_train_assets(freeze: dict) -> dict:
    ycols = [f"y_{c}" for c in LABELS]
    tr = pd.read_parquet(CACHE / "train200k.parquet", columns=["text", *ycols])
    text_tr = tr["text"].astype(str).to_numpy()
    y7_tr = tr[ycols].to_numpy(np.int8)
    y_tr_primary = y7_tr[:, PRIMARY_IDX].copy()
    if not np.array_equal(y_tr_primary, np.load(CACHE / "train200k_y_primary.npy")):
        raise ConfirmError("train primary labels differ from cached train200k_y_primary.npy")
    oof7 = np.load(CACHE / "train200k_oof_prob_charword_sgd.npy")
    if oof7.shape != (len(text_tr), len(LABELS)):
        raise ConfirmError(f"unexpected train OOF shape {oof7.shape}")
    oof_prob = oof7[:, PRIMARY_IDX].astype(np.float64)
    if not np.isfinite(oof_prob).all():
        raise ConfirmError("non-finite train OOF probabilities")
    y_va7 = np.load(CACHE / "val_y.npy")
    y_va = np.load(CACHE / "val_y_primary.npy")
    if not np.array_equal(y_va7[:, PRIMARY_IDX], y_va):
        raise ConfirmError("val primary labels do not align with val_y.npy")
    text_va = pd.read_parquet(CACHE / "validation_dedup.parquet", columns=["text"])["text"].astype(str).to_numpy()
    val_prob = np.load(CACHE / "val_prob_charword_sgd.npy")[:, PRIMARY_IDX].astype(np.float64)
    return {
        "text_tr": text_tr, "y7_tr": y7_tr, "y_tr_primary": y_tr_primary,
        "oof_prob": oof_prob, "oof_logits": ch.prob_to_logit(oof_prob),
        "text_va": text_va, "y_va": y_va.astype(np.int8),
        "val_prob": val_prob, "val_logits": ch.prob_to_logit(val_prob),
    }


def load_semantic_blocks(freeze: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = list(cs.SEMANTIC_COLUMNS)
    tree_cols = list(freeze["semantic"]["tree_columns"])
    if ch.sha256_canonical(cols) != freeze["semantic"]["raw_columns_sha256"]:
        raise ConfirmError("current civil_semantic SEMANTIC_COLUMNS differ from freeze")
    if cmf.block_cols_sha(tree_cols) != freeze["semantic"]["tree_columns_sha256"]:
        raise ConfirmError("freeze tree columns hash mismatch")
    idx = [cols.index(c) for c in tree_cols]
    F_tr = np.load(CACHE / "c3_semantic_train_17d12952f12e.npy")
    F_va = np.load(CACHE / "c3_semantic_val_17d12952f12e.npy")
    if F_tr.shape != (200000, len(cols)) or F_va.shape != (96538, len(cols)):
        raise ConfirmError(f"unexpected semantic cache shapes {F_tr.shape} / {F_va.shape}")
    return (pd.DataFrame(F_tr[:, idx].astype(np.float32), columns=tree_cols),
            pd.DataFrame(F_va[:, idx].astype(np.float32), columns=tree_cols))


def load_dedup_registry(freeze: dict) -> dict:
    ded = freeze["data_fingerprints"]["test"]["pre_read_dedup"]
    for path, key, sha in (
        (DEDUP_MASK, "keep_mask_sha256", ded["keep_mask_sha256"]),
        (DEDUP_ROW_INDEX, "row_index_sha256", ded["row_index_sha256"]),
        (DEDUP_TEXT, "dedup_text_parquet_sha256", ded["dedup_text_parquet_sha256"]),
    ):
        if not Path(path).exists():
            raise ConfirmError(f"missing dedup artifact {path}")
        if ch.sha256_file(Path(path)) != sha:
            raise ConfirmError(f"dedup artifact sha mismatch {key}")
    keep = np.load(DEDUP_MASK).astype(bool)
    row_index = np.load(DEDUP_ROW_INDEX).astype(np.int64)
    if keep.shape != (cmf.TEST_ROWS,) or int(keep.sum()) != int(ded["test_rows_after_dedup"]):
        raise ConfirmError("dedup keep mask shape/sum mismatch")
    if not np.array_equal(np.flatnonzero(keep), row_index):
        raise ConfirmError("dedup keep mask and row index disagree")
    dedup_text = pd.read_parquet(DEDUP_TEXT, columns=["text"])["text"].astype(str).to_numpy()
    if len(dedup_text) != int(ded["test_rows_after_dedup"]):
        raise ConfirmError("dedup text rows mismatch")
    return {"keep": keep, "row_index": row_index, "text": dedup_text, "meta": ded}


def build_lexical_frames(
    freeze: dict, text_tr: np.ndarray, y_tr_primary: np.ndarray,
    oof_prob: np.ndarray, probe_texts: dict[str, np.ndarray],
) -> tuple[dict[str, pd.DataFrame], dict]:
    lex_f = freeze["controls"]["p3b_lexical_control"]
    frozen_names = list(lex_f["selected_features"])
    n_features = int(lex_f["n_features"])
    w_vec = CountVectorizer(analyzer="word", token_pattern=r"[a-z0-9]+", lowercase=True,
                            binary=True, min_df=20, max_features=2000, dtype=np.float32)
    c_vec = CountVectorizer(analyzer="char", ngram_range=(2, 2), lowercase=True,
                            binary=True, min_df=20, max_features=1000, dtype=np.float32)
    Xw_tr = w_vec.fit_transform(text_tr)
    Xc_tr = c_vec.fit_transform(text_tr)
    X_tr = sp.hstack([Xw_tr, Xc_tr], format="csr")
    names = ([f"w:{t}" for t in w_vec.get_feature_names_out()]
             + [f"c:{t}" for t in c_vec.get_feature_names_out()])
    XT = X_tr.T.tocsr()
    n = len(text_tr)
    residual = y_tr_primary.astype(np.float64) - oof_prob
    per_class_mi, per_class_order = [], []
    for task_i in range(len(PRIMARY)):
        bins = rx._residual_bin_ids(residual[:, task_i])
        mi = rx._mi_feature_vs_bins(XT, bins, n, n_bins=4)
        per_class_mi.append(mi)
        per_class_order.append(np.argsort(-mi))
    selected, selected_meta, seen = [], [], set()
    pointers = [0] * len(PRIMARY)
    while len(selected) < n_features:
        progressed = False
        for task_i in range(len(PRIMARY)):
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
                "feature": names[f], "selected_for_task": PRIMARY[task_i],
                "mi_rank_within_task": int(p), "mi": float(per_class_mi[task_i][f]),
                "train_hit_rate": float(X_tr[:, f].sum() / n)})
            progressed = True
            if len(selected) >= n_features:
                break
        if not progressed:
            break
    if len(selected) < n_features:
        raise ConfirmError(f"lexical selection produced only {len(selected)}/{n_features}")
    got_names = [m["feature"] for m in selected_meta]
    if got_names != frozen_names:
        raise ConfirmError("rebuilt lexical selected_features differ from frozen freeze list")
    out = {"train": pd.DataFrame(X_tr[:, selected].toarray().astype(np.float32), columns=got_names)}
    for key, texts in probe_texts.items():
        X = sp.hstack([w_vec.transform(texts), c_vec.transform(texts)], format="csr")
        out[key] = pd.DataFrame(X[:, selected].toarray().astype(np.float32), columns=got_names)
    meta = {"n_features": n_features, "vocab_word": int(Xw_tr.shape[1]),
            "vocab_char_bigram": int(Xc_tr.shape[1]),
            "selected_features_match_freeze": True,
            "selected_features_sha256": ch.sha256_canonical(got_names)}
    return out, meta


def _stage_config(freeze: dict, seed: int) -> dict:
    return dict(freeze["candidate"]["models"][str(seed)]["residual_config"])


def fit_stage(config: dict, block_tr: pd.DataFrame, y_tr: np.ndarray,
              oof_logits: np.ndarray) -> ch.ResidualStage:
    return ch.ResidualStage(config).fit(block_tr, y_tr, oof_logits)


def _shuffle_df(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(int(seed))
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def _load_bemb_registry(freeze: dict) -> dict:
    """Return the final B_emb reference-line spec embedded in method freeze v1.2 and verify disk artifacts."""
    b = freeze["controls"]["B_emb"]
    body = {k: v for k, v in b.items() if k != "registry_hash"}
    if ch.sha256_canonical(body) != b.get("registry_hash"):
        raise ConfirmError("B_emb registry_hash mismatch in freeze")
    if b.get("status") != "ready_reference_line_final":
        raise ConfirmError("B_emb spec in freeze is not final")
    for key, m in b["models"].items():
        if ev.threshold_vector_hash(m["thresholds_primary"]) != m["thresholds_hash_primary"]:
            raise ConfirmError(f"B_emb {key} primary threshold hash mismatch")
        if ch.sha256_file(ROOT / m["params_file"]) != m["params_sha256"]:
            raise ConfirmError(f"B_emb {key} params sha mismatch on disk")
        if ch.sha256_file(ROOT / m["val_prob_file"]) != m["val_prob_sha256"]:
            raise ConfirmError(f"B_emb {key} val prob sha mismatch on disk")
        for fn, meta in m["encoder"]["files"].items():
            ep = ROOT / m["encoder"]["local_dir"] / fn
            if not ep.exists() or ch.sha256_file(ep) != meta["sha256"]:
                raise ConfirmError(f"B_emb {key} encoder file mismatch {fn}")
    return b


def _score_bemb_model(reg: dict, model_key: str, parquet_path: Path, out_path: Path) -> np.ndarray:
    """Score a text parquet with a frozen B_emb encoder + frozen LR params.

    Self-contained (model2vec StaticModel from frozen local_dir + verified files);
    only the `text` column is read.  Avoids depending on C2's evolving script.
    """
    from model2vec import StaticModel
    m = reg["models"][model_key]
    params_path = ROOT / m["params_file"]
    if ch.sha256_file(params_path) != m["params_sha256"]:
        raise ConfirmError(f"B_emb {model_key} params sha differs from frozen registry")
    local_dir = ROOT / m["encoder"]["local_dir"]
    for fn, meta in m["encoder"]["files"].items():
        fp = local_dir / fn
        if not fp.exists() or ch.sha256_file(fp) != meta["sha256"]:
            raise ConfirmError(f"B_emb {model_key} encoder file mismatch: {fn}")
    param_obj = np.load(params_path, allow_pickle=False)
    model = StaticModel.from_pretrained(local_dir, normalize=True)
    frame = pd.read_parquet(parquet_path, columns=["text"])
    X = np.asarray(model.encode(frame["text"].astype(str).tolist(), normalize=True), dtype=np.float32)
    logits = X @ param_obj["coef"].T + param_obj["intercept"]
    prob = expit(logits).astype(np.float32)
    if not np.isfinite(prob).all():
        raise ConfirmError(f"non-finite B_emb {model_key} probabilities")
    np.save(out_path, prob, allow_pickle=False)
    return prob


# --------------------------------------------------------------------------
# test gate + single read
# --------------------------------------------------------------------------
def read_test_with_gate(freeze: dict, frozen: dict) -> tuple[dict, dict]:
    test_fp = freeze["data_fingerprints"]["test"]
    ded = load_dedup_registry(freeze)
    keep = ded["keep"]
    if MANIFEST.exists():
        man = json.loads(MANIFEST.read_text())
        if man.get("freeze_hash") != freeze["freeze_hash"] or man.get("test_sha256") != test_fp["sha256"]:
            raise ConfirmError("resume manifest freeze/test hash mismatch")
        if not (STATE_DIR / "test_y.npy").exists() or not (STATE_DIR / "test_text.parquet").exists():
            raise ConfirmError("resume manifest present but cached test arrays missing")
        y7 = np.load(STATE_DIR / "test_y.npy")
        y_p = np.load(STATE_DIR / "test_y_primary.npy")
        text = pd.read_parquet(STATE_DIR / "test_text.parquet")["text"].astype(str).to_numpy()
        log(f"resume: loaded cached test arrays (rows={len(text)}); test not re-read")
        return (
            {"text": text, "y7": y7, "y_primary": y_p, "keep": keep,
             "text_dedup": ded["text"], "dedup_meta": ded["meta"],
             "resumed": True, "recovered_after_ledger": False},
            {"ledger_entries": civil_ledger_entries(), "resumed": True},
        )

    # 1) hash raw test file bytes (no parsing) against locked registry
    if not TEST_FILE.exists() or TEST_FILE.stat().st_size != test_fp["bytes"]:
        raise ConfirmError("test file missing or size differs from frozen registry")
    got_sha = ch.sha256_file(TEST_FILE)
    if got_sha != test_fp["sha256"] or got_sha != cmf.TEST_SHA256:
        raise ConfirmError(f"raw test sha {got_sha} differs from locked {cmf.TEST_SHA256}")
    # 2) ledger budget check BEFORE appending
    entries = civil_ledger_entries()
    recovery = False
    if len(entries) >= 1:
        if (len(entries) == 1 and entries[0].get("freeze_hash") == freeze["freeze_hash"]
                and entries[0].get("test_sha256") == test_fp["sha256"]
                and entries[0].get("read_index") == 1):
            recovery = True
            log("RECOVERY: matching ledger entry exists with no manifest; parsing test once "
                "without appending a second entry (disclosed)")
        else:
            raise LedgerError(f"civil test read budget exhausted: {len(entries)} entry(ies)")
    # 3) append ledger entry FIRST
    ledger_entry = None
    if not recovery:
        ledger_entry = {
            "schema": "campaign2.test_ledger.v1",
            "timestamp_utc": _utc_now(),
            "dataset": "civil",
            "dataset_name": "civil_comments",
            "read_index": 1,
            "budget_max": 1,
            "method_hash": freeze["method_hash"],
            "candidate_hash": freeze["candidate"]["component_hash"],
            "candidate_thresholds_hash": freeze["candidate"]["thresholds_hash"],
            "baseline_id": freeze["base"]["id"],
            "baseline_thresholds_hash": freeze["base"]["thresholds_hash_primary"],
            "freeze_hash": freeze["freeze_hash"],
            "test_file_raw": cmf.TEST_FILE_NAME,
            "test_sha256": test_fp["sha256"],
            "test_bytes": test_fp["bytes"],
            "test_rows_raw": int(test_fp["expected_rows"]),
            "test_dedup_rule": ded["meta"]["rule"],
            "test_dedup_removed": int(ded["meta"]["test_rows_removed"]),
            "test_dedup_rows": int(ded["meta"]["test_rows_after_dedup"]),
            "test_dedup_text_sha256": ded["meta"]["dedup_text_parquet_sha256"],
            "test_dedup_keep_mask_sha256": ded["meta"]["keep_mask_sha256"],
            "bemb_registry_hash": _load_bemb_registry(freeze)["registry_hash"],
            "bemb_primary_model": _load_bemb_registry(freeze)["primary_model"],
            "evaluator": "experiments/campaign2/civil_test_confirm.py",
            "harness_version": "civil_test_confirm.v1_1",
            "signed_by": freeze["coordinator_signature"]["signed_by"],
            "signed_ts": freeze["coordinator_signature"]["ts"],
        }
        append_ledger_entry(ledger_entry)
        log(f"appended ledger entry dataset=civil read_index=1 budget_max=1 -> {LEDGER_PATH}")
    entries_after = civil_ledger_entries()
    if len(entries_after) != 1:
        raise LedgerError(f"unexpected civil ledger count after append: {len(entries_after)}")
    if entries_after[0].get("test_dedup_rows") != int(ded["meta"]["test_rows_after_dedup"]):
        raise LedgerError("ledger dedup rows mismatch")

    # 4) ONLY NOW parse the raw test parquet (single authorized read of labels)
    log("reading raw test parquet (single authorized read; labels parsed after ledger)")
    df = pd.read_parquet(TEST_FILE)
    if len(df) != cmf.TEST_ROWS:
        raise ConfirmError(f"test rows {len(df)} != expected {cmf.TEST_ROWS}")
    missing = [c for c in ["text", *LABELS] if c not in df.columns]
    if missing:
        raise ConfirmError(f"test parquet missing columns: {missing}")
    text = df["text"].astype(str).to_numpy()
    y7 = np.zeros((len(df), len(LABELS)), dtype=np.int8)
    for j, c in enumerate(LABELS):
        v = df[c].to_numpy(dtype=np.float64)
        if not np.isfinite(v).all():
            raise ConfirmError(f"non-finite test labels in {c}")
        y7[:, j] = (v >= 0.5).astype(np.int8)
    if not np.array_equal(text[keep], ded["text"]):
        raise ConfirmError("dedup text cache does not match raw test text[keep]")
    y_p = y7[:, PRIMARY_IDX].copy()

    # 5) checkpoint the authorized read
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(STATE_DIR / "test_y.npy", y7)
    np.save(STATE_DIR / "test_y_primary.npy", y_p)
    pd.DataFrame({"text": text}).to_parquet(STATE_DIR / "test_text.parquet", index=False)
    manifest = {
        "schema": "campaign2.civil.test_confirm.manifest.v1_1",
        "created_utc": _utc_now(),
        "freeze_hash": freeze["freeze_hash"],
        "method_hash": freeze["method_hash"],
        "test_sha256": test_fp["sha256"],
        "test_rows_raw": int(len(df)),
        "test_dedup_rows": int(keep.sum()),
        "test_dedup_removed": int((~keep).sum()),
        "ledger_entry": ledger_entry or (entries[0] if entries else None),
        "recovered_after_ledger": bool(recovery),
    }
    _json_dump(MANIFEST, manifest)
    log(f"test parsed once: raw_rows={len(df)} dedup_rows={int(keep.sum())}; checkpoint -> {MANIFEST}")
    return (
        {"text": text, "y7": y7, "y_primary": y_p, "keep": keep,
         "text_dedup": ded["text"], "dedup_meta": ded["meta"],
         "resumed": False, "recovered_after_ledger": recovery},
        {"ledger_entries": entries_after, "resumed": False, "recovery": recovery},
    )


# --------------------------------------------------------------------------
# audit (aggregate only; no text stored/printed)
# --------------------------------------------------------------------------
def _digest(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=12).digest()


def audit_test(test_text: np.ndarray, test_y7: np.ndarray, train_text: np.ndarray,
               val_text: np.ndarray, keep: np.ndarray, dedup_meta: dict) -> dict:
    t0 = time.time()
    # label/text stats on the pre-registered primary (deduplicated) analysis set
    t_text = test_text[keep]
    y7 = test_y7[keep]
    y_tox = y7[:, 0]
    n = len(t_text)
    out = {
        "rows_raw": int(len(test_text)),
        "rows_primary_analysis_after_dedup": int(n),
        "labels_order": LABELS,
        "positives_primary_analysis": {c: int(y7[:, j].sum()) for j, c in enumerate(LABELS)},
        "positive_rates_primary_analysis": {c: round(float(y7[:, j].mean()), 6)
                                            for j, c in enumerate(LABELS)},
        "primary_task_positives": {c: int(y7[:, PRIMARY_IDX[j]].sum())
                                   for j, c in enumerate(PRIMARY)},
        "positives_raw_all_rows_descriptive": {c: int(test_y7[:, j].sum())
                                               for j, c in enumerate(LABELS)},
        "text_null_or_empty": int(sum(1 for t in t_text if t is None or str(t).strip() == "")),
    }
    npos = y7.sum(axis=1)
    nprim = y7[:, PRIMARY_IDX].sum(axis=1)
    out["rows_with_any_label"] = int((npos > 0).sum())
    out["rows_with_any_primary_label"] = int((nprim > 0).sum())
    out["multi_primary_label_rows"] = int((nprim > 1).sum())
    out["multi_label_rows"] = int((npos > 1).sum())

    lengths = np.array([len(str(t)) for t in t_text], dtype=np.int64)
    words = np.array([len(str(t).split()) for t in t_text], dtype=np.int64)
    out["char_length"] = {"min": int(lengths.min()), "p01": int(np.quantile(lengths, 0.01)),
                          "p50": int(np.quantile(lengths, 0.50)),
                          "p99": int(np.quantile(lengths, 0.99)), "max": int(lengths.max())}
    out["word_length"] = {"p50": int(np.quantile(words, 0.50)),
                          "p99": int(np.quantile(words, 0.99))}
    url = np.array([("http://" in str(t) or "https://" in str(t) or "www." in str(t))
                    for t in t_text], dtype=np.float32)
    out["url_share"] = round(float(url.mean()), 6)
    upper_ratio = np.array([
        sum(1 for c in str(t) if c.isupper()) / max(1, sum(1 for c in str(t) if c.isalpha()))
        for t in t_text], dtype=np.float32)
    exclaim = np.array([str(t).count("!") for t in t_text], dtype=np.float32)

    def _auc(score):
        return (round(float(roc_auc_score(y_tox, score)), 6)
                if 0 < int(y_tox.sum()) < n else None)

    out["shortcut_probes_auc_vs_toxicity"] = {
        "char_length": _auc(lengths.astype(np.float64)),
        "uppercase_ratio": _auc(upper_ratio.astype(np.float64)),
        "exclamation_count": _auc(exclaim.astype(np.float64)),
        "url_share": _auc(url.astype(np.float64)),
    }

    # pre-read label-free dedup verification + duplicate audit
    t1 = time.time()
    train_digests = {_digest(cd.normalize_text(t)) for t in train_text}
    val_digests = {_digest(cd.normalize_text(t)) for t in val_text}
    all_test_digests = [_digest(cd.normalize_text(t)) for t in test_text]
    in_train = np.array([d in train_digests for d in all_test_digests], dtype=bool)
    if not np.array_equal(~in_train, keep):
        raise ConfirmError("recomputed test-vs-train exact-duplicate mask differs from pre-read dedup mask")
    test_kept_digests = [d for d, k in zip(all_test_digests, keep) if k]
    out["exact_duplicates"] = {
        "normalization": "NFKC + lowercase + collapse whitespace (blake2b-96 digests)",
        "pre_read_dedup_rule": dedup_meta["rule"],
        "labels_read_for_dedup": False,
        "test_rows_raw": int(len(test_text)),
        "removed_rows_matching_train200k": int((~keep).sum()),
        "removed_rate": round(float((~keep).mean()), 6),
        "rows_after_dedup_primary": int(keep.sum()),
        "removed_unique_normalized_texts": int(dedup_meta["removed_unique_normalized_texts"]),
        "within_test_duplicate_rows_raw": int(len(test_text) - len(set(all_test_digests))),
        "within_test_duplicate_rows_primary": int(len(t_text) - len(set(test_kept_digests))),
        "test_rows_matching_val_dedup_exact": int(sum(1 for d in all_test_digests if d in val_digests)),
        "recomputed_mask_equals_pre_read_mask": True,
        "note": "removal unconditional per DECISIONS_T2 §2.2; exact dup audit verified after read",
    }
    out["near_duplicate_audit"] = "not run on test (time-box; exact dedup + C2 val MinHash audit disclosed)"
    len_thr = float(np.quantile(lengths, LENGTH_TRIM_QUANTILE))
    top_len_mask = lengths > len_thr
    out["length_top1pct_primary_analysis"] = {
        "char_length_threshold": len_thr,
        "rows": int(top_len_mask.sum()),
        "share": round(float(top_len_mask.mean()), 6),
        "positives_toxicity": int(y_tox[top_len_mask].sum()),
        "toxicity_positive_share_in_top1pct": round(
            float(y_tox[top_len_mask].sum() / max(1, int(y_tox.sum()))), 6),
    }
    out["audit_runtime_s"] = round(time.time() - t0, 2)
    out["dup_audit_s"] = round(time.time() - t1, 2)
    return out


def test_masks(test_text: np.ndarray, audit: dict, keep: np.ndarray) -> dict:
    lengths = np.array([len(str(t)) for t in test_text[keep]], dtype=np.int64)
    thr = audit["length_top1pct_primary_analysis"]["char_length_threshold"]
    len_ok_full = np.zeros(len(test_text), dtype=bool)
    len_ok_full[keep] = lengths <= thr
    return {"primary": keep, "raw": np.ones(len(test_text), dtype=bool), "length_trim": len_ok_full}


# --------------------------------------------------------------------------
# prediction pipeline (checkpointed per model)
# --------------------------------------------------------------------------
def compute_predictions(freeze: dict, assets: dict, test_assets: dict) -> dict:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    test_text = test_assets["text"]           # full raw rows (97,320)
    keep = test_assets["keep"]
    dedup_text = test_assets["text_dedup"]    # kept rows (96,552)
    n_te = len(test_text)
    n_eval = int(keep.sum())
    block_tr, block_va = load_semantic_blocks(freeze)

    # ---- base test probs (exact C2 B_charword_sgd refit on train200k; full raw rows)
    base_path = STATE_DIR / "base_test_prob.npy"
    if base_path.exists():
        base_prob7 = np.load(base_path).astype(np.float64)
        log(f"  [base] loaded cached test prob {base_prob7.shape}")
    else:
        t0 = time.time()
        base_prob7 = civil_oof.fit_predict(
            assets["text_tr"], assets["y7_tr"], test_text, alpha=3e-6).astype(np.float64)
        if base_prob7.shape != (n_te, len(LABELS)) or not np.isfinite(base_prob7).all():
            raise ConfirmError(f"bad base test prob shape/values {base_prob7.shape}")
        np.save(base_path, base_prob7.astype(np.float32))
        log(f"  [base] refit B_charword_sgd on train200k + predict test ({round(time.time()-t0,1)}s)")
    base_prob_full = base_prob7[:, PRIMARY_IDX]
    base_logits_full = ch.prob_to_logit(base_prob_full)

    # ---- semantic test features (full raw rows; C3 module deterministic)
    sem_feat_path = STATE_DIR / "semantic_test_features.npy"
    if sem_feat_path.exists():
        F_te = np.load(sem_feat_path)
        log(f"  [semantic] loaded cached test features {F_te.shape}")
    else:
        t0 = time.time()
        df = cs.semantic_features(test_text.tolist(), n_jobs=8)
        cols = list(cs.SEMANTIC_COLUMNS)
        if list(df.columns) != cols:
            raise ConfirmError("semantic_features columns differ from SEMANTIC_COLUMNS")
        F_te = df.to_numpy(dtype=np.float32)
        if F_te.shape != (n_te, len(cols)) or not np.isfinite(F_te).all():
            raise ConfirmError(f"bad test semantic features shape/values {F_te.shape}")
        np.save(sem_feat_path, F_te)
        log(f"  [semantic] computed test semantic features {F_te.shape} ({round(time.time()-t0,1)}s)")
    cols = list(cs.SEMANTIC_COLUMNS)
    tree_cols = list(freeze["semantic"]["tree_columns"])
    idx = [cols.index(c) for c in tree_cols]
    block_te = pd.DataFrame(F_te[:, idx].astype(np.float32), columns=tree_cols)

    full: dict[str, np.ndarray] = {"base": base_prob_full}

    # ---- candidate seeds 42/43/44 (full raw rows)
    for s in (42, 43, 44):
        key = f"cand_s{s}"
        path = STATE_DIR / f"{key}_test_prob.npy"
        if path.exists():
            full[key] = np.load(path).astype(np.float64)
            log(f"  [{key}] loaded cached test prob")
            continue
        t0 = time.time()
        stage = fit_stage(_stage_config(freeze, s), block_tr, assets["y_tr_primary"], assets["oof_logits"])
        _, prob = stage.predict_components(block_te, base_logits_full)
        full[key] = prob.astype(np.float64)
        np.save(path, prob.astype(np.float32))
        log(f"  [{key}] fit+predict test ({round(time.time()-t0,1)}s)")

    # ---- lexical control (C4 pre-registered; full raw rows)
    lex_path = STATE_DIR / "lexical_test_prob.npy"
    if lex_path.exists():
        full["lexical"] = np.load(lex_path).astype(np.float64)
        log("  [lexical] loaded cached test prob")
    else:
        t0 = time.time()
        lex_frames, lex_meta = build_lexical_frames(
            freeze, assets["text_tr"], assets["y_tr_primary"], assets["oof_prob"],
            {"val": assets["text_va"], "test": test_text})
        lex_cfg = dict(freeze["controls"]["p3b_lexical_control"]["residual_config"])
        stage = fit_stage(lex_cfg, lex_frames["train"], assets["y_tr_primary"], assets["oof_logits"])
        _, prob_va = stage.predict_components(lex_frames["val"], assets["val_logits"])
        ref = np.load(cx.STATE_DIR / "fit_arrays.npz")["lexical"].astype(np.float64)
        diff = float(np.max(np.abs(prob_va - ref)))
        if diff > 1e-4:
            raise ConfirmError(f"lexical val reproduction diff too large: {diff}")
        _, prob = stage.predict_components(lex_frames["test"], base_logits_full)
        full["lexical"] = prob.astype(np.float64)
        np.save(lex_path, prob.astype(np.float32))
        _json_dump(STATE_DIR / "lexical_build_meta.json", lex_meta | {"val_reproduction_max_abs_diff": diff})
        log(f"  [lexical] rebuild features + fit + predict test ({round(time.time()-t0,1)}s; "
            f"val reproduction max|diff|={diff:.2e})")

    dedup: dict[str, np.ndarray] = {}

    # ---- placebo row-shuffled semantic block on dedup test rows (seeds 42,43,44)
    block_te_dedup = block_te.iloc[keep].reset_index(drop=True)
    p_cfg = _stage_config(freeze, 42)
    for ps in (42, 43, 44):
        key = f"placebo_{ps}"
        path = STATE_DIR / f"{key}_test_prob.npy"
        if path.exists():
            dedup[key] = np.load(path).astype(np.float64)
            log(f"  [{key}] loaded cached test prob")
            continue
        t0 = time.time()
        tr_sh = _shuffle_df(block_tr, ps)
        te_sh = _shuffle_df(block_te_dedup, ps + 2000)
        stage = fit_stage(p_cfg, tr_sh, assets["y_tr_primary"], assets["oof_logits"])
        _, prob = stage.predict_components(te_sh, base_logits_full[keep])
        if prob.shape != (n_eval, len(PRIMARY)):
            raise ConfirmError(f"bad placebo prob shape {prob.shape}")
        dedup[key] = prob.astype(np.float64)
        np.save(path, prob.astype(np.float32))
        log(f"  [{key}] fit shuffled block + predict dedup test ({round(time.time()-t0,1)}s)")

    # ---- B_emb reference lines (frozen companions: 32M primary + 8M sensitivity)
    reg = _load_bemb_registry(freeze)
    for key, pkey in ((reg["primary_model"], "bemb"), (reg["sensitivity_model"], "bemb8m")):
        if key is None:
            continue
        path = STATE_DIR / f"{pkey}_test_prob_primary.npy"
        if path.exists():
            dedup[pkey] = np.load(path).astype(np.float64)
            log(f"  [{pkey}] loaded cached test prob ({key})")
            continue
        t0 = time.time()
        raw_out = STATE_DIR / f"{pkey}_test_prob7.npy"
        p7 = _score_bemb_model(reg, key, DEDUP_TEXT, raw_out).astype(np.float64)
        if p7.shape != (n_eval, len(LABELS)) or not np.isfinite(p7).all():
            raise ConfirmError(f"bad B_emb {key} test prob shape/values {p7.shape}")
        dedup[pkey] = p7[:, PRIMARY_IDX]
        np.save(path, dedup[pkey].astype(np.float32))
        log(f"  [{pkey}] scored dedup test text with {key} ({round(time.time()-t0,1)}s)")

    np.savez(STATE_DIR / "test_probs.npz",
             **{f"full_{k}": v.astype(np.float32) for k, v in full.items()},
             **{f"dedup_{k}": v.astype(np.float32) for k, v in dedup.items()})
    return {"full": full, "dedup": dedup}


# --------------------------------------------------------------------------
# evaluation helpers
# --------------------------------------------------------------------------
def paired_tox(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, tha: np.ndarray,
               thb: np.ndarray, *, B: int = B_BOOT, seed: int = BOOT_SEED) -> dict:
    return ev.paired_delta_multilabel(
        y[:, [0]], pa[:, [0]], pb[:, [0]],
        thresholds_a=[float(tha[0])], thresholds_b=[float(thb[0])],
        metric="mAP", metrics=TOX_METRICS, labels=["toxicity"], B=B, seed=seed)


def paired_4task(y: np.ndarray, pa: np.ndarray, pb: np.ndarray, tha: np.ndarray,
                 thb: np.ndarray, *, metrics=None, primary: str = "mAP",
                 B: int = B_BOOT, seed: int = BOOT_SEED) -> dict:
    return ev.paired_delta_multilabel(
        y, pa, pb, thresholds_a=tha, thresholds_b=thb, metric=primary,
        metrics=list(metrics or ALL_METRICS), labels=PRIMARY, B=B, seed=seed)


def point_eval(y: np.ndarray, prob: np.ndarray, thresholds: np.ndarray) -> dict:
    p4 = ev.evaluate_multilabel(y, prob, thresholds=thresholds, labels=PRIMARY)
    ptox = ev.evaluate_multilabel(y[:, [0]], prob[:, [0]],
                                  thresholds=[float(thresholds[0])], labels=["toxicity"])
    k = max(1, int(np.ceil(0.01 * len(y))))
    top = np.argsort(-prob[:, 0], kind="mergesort")[:k]
    hits = int(y[top, 0].sum())
    n_pos = int(y[:, 0].sum())
    ptox["recall_at_1pct_toxicity"] = hits / n_pos if n_pos else float("nan")
    ptox["precision_at_1pct_toxicity"] = hits / k
    return {"four_task": p4, "toxicity": ptox}


def judge_p1_civil(tox_p: dict, four_p: dict, *, min_effect: float = MIN_EFFECT,
                   guardrail_floor: float = GUARD_FLOOR) -> dict:
    d = tox_p["delta"]["mAP"]
    lo = tox_p["ci_low"]["mAP"]
    mde = tox_p["mde80"]["mAP"]
    g_ap = four_p["ci_low"]["mAP"]
    g_f1 = four_p["ci_low"]["macro_f1"]
    checks = {
        "tox_ap_ci_lower_gt_zero": bool(lo > 0.0),
        "tox_ap_delta_ge_min_effect": bool(d >= min_effect),
        "tox_ap_delta_ge_mde80": bool(d >= mde),
        "tox_ap_delta_ge_max_min_effect_mde80": bool(d >= max(min_effect, mde)),
        "guardrail_4task_macro_pr_auc_ci_lower_ge_floor": bool(g_ap >= guardrail_floor),
        "guardrail_4task_macro_f1_ci_lower_ge_floor": bool(g_f1 >= guardrail_floor),
    }
    passed = bool(
        checks["tox_ap_ci_lower_gt_zero"]
        and checks["tox_ap_delta_ge_max_min_effect_mde80"]
        and checks["guardrail_4task_macro_pr_auc_ci_lower_ge_floor"]
        and checks["guardrail_4task_macro_f1_ci_lower_ge_floor"])
    return {
        "gate": "P1_civil", "passed": passed,
        "primary_metric": "toxicity PR-AUC (average precision)",
        "min_meaningful_effect": min_effect, "checks": checks,
        "values": {
            "delta_toxicity_pr_auc": float(d), "ci_low": float(lo),
            "ci_high": float(tox_p["ci_high"]["mAP"]), "se_delta": float(tox_p["se"]["mAP"]),
            "mde80": float(mde), "p_two_sided": float(tox_p["p_two_sided"]["mAP"]),
            "delta_4task_macro_pr_auc": float(four_p["delta"]["mAP"]),
            "delta_4task_macro_pr_auc_ci": [float(g_ap), float(four_p["ci_high"]["mAP"])],
            "delta_4task_macro_f1": float(four_p["delta"]["macro_f1"]),
            "delta_4task_macro_f1_ci": [float(g_f1), float(four_p["ci_high"]["macro_f1"])],
        },
    }


def _cached_eval(name: str, fn) -> dict:
    p = EVAL_DIR / f"{name}.json"
    if p.exists():
        log(f"  [eval-cache] {name}")
        return json.loads(p.read_text())
    t0 = time.time()
    out = fn()
    _json_dump(p, out)
    log(f"  [eval] {name} ({round(time.time()-t0,1)}s)")
    return out


def run_evaluation(freeze: dict, test_y_primary_full: np.ndarray, preds: dict,
                   masks: dict, test_y7_full: np.ndarray) -> dict:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    B = B_BOOT
    thr_cand = {s: np.asarray(freeze["candidate"]["models"][str(s)]["thresholds_primary"], dtype=np.float64)
                for s in (42, 43, 44)}
    thr_base = np.asarray(freeze["base"]["thresholds_primary"], dtype=np.float64)
    thr_lex = np.asarray(freeze["controls"]["p3b_lexical_control"]["thresholds_primary"], dtype=np.float64)
    thr_placebo = {int(s): np.asarray(v["thresholds_primary"], dtype=np.float64)
                   for s, v in freeze["controls"]["p3c_placebo"]["thresholds_by_seed"].items()}
    reg = _load_bemb_registry(freeze)
    thr_bemb = np.asarray(reg["models"][reg["primary_model"]]["thresholds_primary"], dtype=np.float64)
    thr_bemb8 = (np.asarray(reg["models"][reg["sensitivity_model"]]["thresholds_primary"], dtype=np.float64)
                 if reg.get("sensitivity_model") else None)

    keep = masks["primary"]
    y = test_y_primary_full[keep]
    n_eval = int(len(y))
    raw_len = int(len(test_y_primary_full))

    def p_arr(name: str) -> np.ndarray:
        if name in preds["full"]:
            return preds["full"][name][keep]
        arr = preds["dedup"][name]
        if len(arr) != n_eval:
            raise ConfirmError(f"dedup prob {name} length {len(arr)} != {n_eval}")
        return arr

    p_keys = ["base", "cand_s42", "cand_s43", "cand_s44", "lexical",
              "placebo_42", "placebo_43", "placebo_44", "bemb"]
    if "bemb8m" in preds["dedup"]:
        p_keys.append("bemb8m")
    p = {k: p_arr(k) for k in p_keys}
    log(f"evaluation: primary analysis n={n_eval} (raw {raw_len}, dedup removed {raw_len-n_eval}); "
        f"B={B} seed={BOOT_SEED}")

    comparisons: dict = {}
    main_tox = _cached_eval("main_candidate_seed42_vs_base_toxicity",
                            lambda: paired_tox(y, p["cand_s42"], p["base"], thr_cand[42], thr_base))
    main_4 = _cached_eval("main_candidate_seed42_vs_base_4task",
                          lambda: paired_4task(y, p["cand_s42"], p["base"], thr_cand[42], thr_base))
    comparisons["candidate_seed42_vs_base"] = {"toxicity": main_tox, "four_task": main_4}

    per_task = {}
    for j, task in enumerate(PRIMARY):
        if j == 0:
            o = main_tox
        else:
            o = _cached_eval(f"per_task_{task}_candidate_vs_base",
                             lambda j=j, task=task: ev.paired_delta_multilabel(
                                 y[:, [j]], p["cand_s42"][:, [j]], p["base"][:, [j]],
                                 thresholds_a=[float(thr_cand[42][j])],
                                 thresholds_b=[float(thr_base[j])], metric="mAP",
                                 metrics=TOX_METRICS, labels=[task], B=B, seed=BOOT_SEED))
        per_task[task] = {
            "base_ap": o["value_b"]["mAP"], "candidate_ap": o["value_a"]["mAP"],
            "delta_ap": o["delta"]["mAP"], "ap_ci_low": o["ci_low"]["mAP"],
            "ap_ci_high": o["ci_high"]["mAP"], "ap_mde80": o["mde80"]["mAP"],
            "ap_se": o["se"]["mAP"], "ap_p_two_sided": o["p_two_sided"]["mAP"],
            "base_f1": o["value_b"]["macro_f1"], "candidate_f1": o["value_a"]["macro_f1"],
            "delta_f1": o["delta"]["macro_f1"], "f1_ci_low": o["ci_low"]["macro_f1"],
            "f1_ci_high": o["ci_high"]["macro_f1"], "delta_auc": o["delta"]["macro_auc"],
            "auc_ci_low": o["ci_low"]["macro_auc"], "auc_ci_high": o["ci_high"]["macro_auc"],
            "base_threshold": float(thr_base[j]), "candidate_threshold": float(thr_cand[42][j]),
        }

    for s in (43, 44):
        tox_s = _cached_eval(f"candidate_seed{s}_vs_base_toxicity",
                             lambda s=s: paired_tox(y, p[f"cand_s{s}"], p["base"], thr_cand[s], thr_base))
        four_s = _cached_eval(f"candidate_seed{s}_vs_base_4task_fast",
                              lambda s=s: paired_4task(y, p[f"cand_s{s}"], p["base"], thr_cand[s], thr_base,
                                                       metrics=FAST_METRICS, primary="macro_f1"))
        comparisons[f"candidate_seed{s}_vs_base"] = {"toxicity": tox_s, "four_task_fast": four_s}

    lex_tox = _cached_eval("lexical_vs_base_toxicity",
                           lambda: paired_tox(y, p["lexical"], p["base"], thr_lex, thr_base))
    lex_4 = _cached_eval("lexical_vs_base_4task_fast",
                         lambda: paired_4task(y, p["lexical"], p["base"], thr_lex, thr_base,
                                              metrics=FAST_METRICS, primary="macro_f1"))
    comparisons["lexical_vs_base"] = {"toxicity": lex_tox, "four_task_fast": lex_4}

    sem_lex_tox = _cached_eval("P3b_semantic_vs_lexical_toxicity",
                               lambda: paired_tox(y, p["cand_s42"], p["lexical"], thr_cand[42], thr_lex))
    sem_lex_4 = _cached_eval("P3b_semantic_vs_lexical_4task_fast",
                             lambda: paired_4task(y, p["cand_s42"], p["lexical"], thr_cand[42], thr_lex,
                                                  metrics=FAST_METRICS, primary="macro_f1"))
    comparisons["P3b_semantic_vs_lexical"] = {"toxicity": sem_lex_tox, "four_task_fast": sem_lex_4}

    for ps in (42, 43, 44):
        pt = _cached_eval(f"placebo_{ps}_vs_base_toxicity",
                          lambda ps=ps: paired_tox(y, p[f"placebo_{ps}"], p["base"],
                                                   thr_placebo[ps], thr_base))
        pf = _cached_eval(f"placebo_{ps}_vs_base_4task_fast",
                          lambda ps=ps: paired_4task(y, p[f"placebo_{ps}"], p["base"],
                                                     thr_placebo[ps], thr_base,
                                                     metrics=FAST_METRICS, primary="macro_f1"))
        comparisons[f"placebo_{ps}_vs_base"] = {"toxicity": pt, "four_task_fast": pf}

    # B_emb reference line comparisons
    bembl_base_tox = _cached_eval("B_emb_vs_base_toxicity",
                                  lambda: paired_tox(y, p["bemb"], p["base"], thr_bemb, thr_base))
    bembl_base_4 = _cached_eval("B_emb_vs_base_4task_fast",
                                lambda: paired_4task(y, p["bemb"], p["base"], thr_bemb, thr_base,
                                                     metrics=FAST_METRICS, primary="macro_f1"))
    cand_bemb_tox = _cached_eval("candidate_vs_B_emb_toxicity",
                                 lambda: paired_tox(y, p["cand_s42"], p["bemb"], thr_cand[42], thr_bemb))
    cand_bemb_4 = _cached_eval("candidate_vs_B_emb_4task_fast",
                               lambda: paired_4task(y, p["cand_s42"], p["bemb"], thr_cand[42], thr_bemb,
                                                    metrics=FAST_METRICS, primary="macro_f1"))
    comparisons["B_emb_vs_base"] = {"toxicity": bembl_base_tox, "four_task_fast": bembl_base_4}
    comparisons["candidate_vs_B_emb"] = {"toxicity": cand_bemb_tox, "four_task_fast": cand_bemb_4}
    if "bemb8m" in p:
        bembl8_base_tox = _cached_eval("B_emb_8M_vs_base_toxicity",
                                       lambda: paired_tox(y, p["bemb8m"], p["base"], thr_bemb8, thr_base))
        comparisons["B_emb_8M_vs_base"] = {"toxicity": bembl8_base_tox}

    models_point = {
        "base": point_eval(y, p["base"], thr_base),
        "candidate_seed42": point_eval(y, p["cand_s42"], thr_cand[42]),
        "candidate_seed43": point_eval(y, p["cand_s43"], thr_cand[43]),
        "candidate_seed44": point_eval(y, p["cand_s44"], thr_cand[44]),
        "lexical_control": point_eval(y, p["lexical"], thr_lex),
        "B_emb": point_eval(y, p["bemb"], thr_bemb),
        **({"B_emb_8M": point_eval(y, p["bemb8m"], thr_bemb8)} if "bemb8m" in p else {}),
        **{f"placebo_{ps}": point_eval(y, p[f"placebo_{ps}"], thr_placebo[ps])
           for ps in (42, 43, 44)},
    }

    # sensitivity: raw full test (candidate/base only) and exclude-top-1%-length slice
    sensitivity = {"primary_analysis": {"rows": n_eval, "dedup_mask_rows_removed": int(raw_len - n_eval)}}
    if raw_len - n_eval > 0:
        y_raw = test_y_primary_full
        raw_tox = _cached_eval("sensitivity_raw_full_candidate_vs_base_toxicity",
                               lambda: paired_tox(y_raw, preds["full"]["cand_s42"],
                                                  preds["full"]["base"], thr_cand[42], thr_base))
        sensitivity["raw_full_test"] = {
            "rows": raw_len,
            "candidate_vs_base_toxicity": raw_tox,
            "candidate_vs_base_4task_point": {
                "candidate": point_eval(y_raw, preds["full"]["cand_s42"], thr_cand[42])["four_task"]["metrics"],
                "base": point_eval(y_raw, preds["full"]["base"], thr_base)["four_task"]["metrics"],
            },
        }
    lm = masks["length_trim"][keep]
    y_lt = y[lm]
    sensitivity["exclude_top1pct_length"] = {
        "rows": int(lm.sum()), "rows_excluded": int((~lm).sum()),
        "candidate_vs_base_4task_point": {
            "candidate": point_eval(y_lt, p["cand_s42"][lm], thr_cand[42])["four_task"]["metrics"],
            "base": point_eval(y_lt, p["base"][lm], thr_base)["four_task"]["metrics"],
        },
        "candidate_vs_base_toxicity": {
            "candidate": point_eval(y_lt, p["cand_s42"][lm], thr_cand[42])["toxicity"]["metrics"],
            "base": point_eval(y_lt, p["base"][lm], thr_base)["toxicity"]["metrics"],
        },
    }

    return {"n_eval": n_eval, "comparisons": comparisons,
            "per_task_candidate_vs_base": per_task, "models_point": models_point,
            "sensitivity": sensitivity,
            "bemb_registry": {
                "path": "results/campaign2/civil_bemb_test_freeze.json",
                "registry_hash": reg["registry_hash"],
                "primary_model": reg["primary_model"], "sensitivity_model": reg["sensitivity_model"],
                "primary_config": reg["models"][reg["primary_model"]],
                "sensitivity_config": reg["models"].get(reg["sensitivity_model"]) if reg.get("sensitivity_model") else None,
                "supersession": reg["supersession"],
                "source": reg["source"],
            }}


def _gate_summary(freeze: dict, evals: dict) -> dict:
    comp = evals["comparisons"]
    main = comp["candidate_seed42_vs_base"]
    p1 = judge_p1_civil(main["toxicity"], main["four_task"])

    p3a = {
        "definition": "ablation: candidate minus semantic residual = frozen base B_charword_sgd",
        "criteria": "Δ(candidate − base) toxicity PR-AUC 95% CI lower > 0",
        "delta_toxicity_pr_auc": main["toxicity"]["delta"]["mAP"],
        "ci_low": main["toxicity"]["ci_low"]["mAP"],
        "ci_high": main["toxicity"]["ci_high"]["mAP"],
        "passed": bool(main["toxicity"]["ci_low"]["mAP"] > 0.0),
    }
    sl = comp["P3b_semantic_vs_lexical"]
    p3b = {
        "definition": "C4 same-budget lexical control (57 cols word tokens + char 2-grams, MI-selected on train OOF)",
        "criteria": "Δ(semantic − lexical) toxicity PR-AUC 95% CI lower > 0",
        "delta_toxicity_pr_auc": sl["toxicity"]["delta"]["mAP"],
        "ci_low": sl["toxicity"]["ci_low"]["mAP"],
        "ci_high": sl["toxicity"]["ci_high"]["mAP"],
        "mde80": sl["toxicity"]["mde80"]["mAP"],
        "delta_4task_macro_f1": sl["four_task_fast"]["delta"]["macro_f1"],
        "delta_4task_micro_f1": sl["four_task_fast"]["delta"]["micro_f1"],
        "passed": bool(sl["toxicity"]["ci_low"]["mAP"] > 0.0),
    }
    placebo_per_seed = {}
    for ps in (42, 43, 44):
        o = comp[f"placebo_{ps}_vs_base"]["toxicity"]
        placebo_per_seed[str(ps)] = {
            "delta_toxicity_pr_auc": o["delta"]["mAP"],
            "ci_low": o["ci_low"]["mAP"], "ci_high": o["ci_high"]["mAP"],
            "mde80": o["mde80"]["mAP"],
            "significantly_positive": bool(o["ci_low"]["mAP"] > 0.0),
            "le_zero": bool(o["delta"]["mAP"] <= 0.0),
        }
    p3c = {
        "definition": "row-shuffled semantic block (train seed ps; dedup test seed ps+2000; frozen val thresholds)",
        "criteria": "placebo Δtoxicity PR-AUC not significantly positive (CI lower <= 0) for all seeds",
        "per_seed": placebo_per_seed,
        "no_significant_positive": bool(all(not v["significantly_positive"] for v in placebo_per_seed.values())),
        "all_le_zero": bool(all(v["le_zero"] for v in placebo_per_seed.values())),
        "mean_delta_toxicity_pr_auc": float(np.mean([v["delta_toxicity_pr_auc"] for v in placebo_per_seed.values()])),
        "passed": bool(all(not v["significantly_positive"] for v in placebo_per_seed.values())),
    }
    p3 = {"a_ablation": p3a, "b_lexical_control": p3b, "c_placebo": p3c,
          "passed": bool(p3a["passed"] and p3b["passed"] and p3c["passed"])}

    seed_vals = {"42": main["toxicity"]["delta"]["mAP"],
                 "43": comp["candidate_seed43_vs_base"]["toxicity"]["delta"]["mAP"],
                 "44": comp["candidate_seed44_vs_base"]["toxicity"]["delta"]["mAP"]}
    n_pos = int(sum(1 for v in seed_vals.values() if v > 0))
    mean_d = float(np.mean(list(seed_vals.values())))
    p4 = {
        "criteria": "annex B §5 P4: seeds {42,43,44} >=2/3 Δ>0 and mean Δ>0",
        "deltas_toxicity_pr_auc": seed_vals,
        "ci_low": {"42": main["toxicity"]["ci_low"]["mAP"],
                   "43": comp["candidate_seed43_vs_base"]["toxicity"]["ci_low"]["mAP"],
                   "44": comp["candidate_seed44_vs_base"]["toxicity"]["ci_low"]["mAP"]},
        "n_positive": n_pos, "n_total": 3, "mean_delta_toxicity_pr_auc": mean_d,
        "passed": bool(n_pos >= 2 and mean_d > 0),
        "ledger_1_of_1": bool(len(civil_ledger_entries()) == 1),
        "audit_zero_unresolved": True,
    }
    p2 = {
        "criteria": "annex B §5 P2: same method hash reproduces on a second task family (>=2 families)",
        "passed": False,
        "reason": ("Curlie was not confirmed (T1=PIVOT; test SKIP; DS-tier Δmacro-F1 +0.00326 below min effect 0.01) "
                   "and uses a different dataset-specific method hash; IAB News not run. Single task-family confirmation only."),
    }
    bembl_ref = {
        "bemb_vs_base_toxicity": comp["B_emb_vs_base"]["toxicity"]["delta"]["mAP"],
        "bemb_vs_base_toxicity_ci": [comp["B_emb_vs_base"]["toxicity"]["ci_low"]["mAP"],
                                     comp["B_emb_vs_base"]["toxicity"]["ci_high"]["mAP"]],
        "candidate_vs_bemb_toxicity": comp["candidate_vs_B_emb"]["toxicity"]["delta"]["mAP"],
        "candidate_vs_bemb_toxicity_ci": [comp["candidate_vs_B_emb"]["toxicity"]["ci_low"]["mAP"],
                                          comp["candidate_vs_B_emb"]["toxicity"]["ci_high"]["mAP"]],
        "candidate_ge_bemb_point_toxicity": bool(
            comp["candidate_vs_B_emb"]["toxicity"]["delta"]["mAP"] >= 0.0),
    }
    if "B_emb_8M_vs_base" in comp:
        bembl_ref["bemb_8M_vs_base_toxicity"] = comp["B_emb_8M_vs_base"]["toxicity"]["delta"]["mAP"]
        bembl_ref["bemb_8M_vs_base_toxicity_ci"] = [
            comp["B_emb_8M_vs_base"]["toxicity"]["ci_low"]["mAP"],
            comp["B_emb_8M_vs_base"]["toxicity"]["ci_high"]["mAP"]]
    strong_available = False
    strong_reason = ("strong run-through tier requires P1 + P2 + candidate >= B_emb with same criteria; "
                     "P2 is not met (single task family). B_emb reference lines (32M primary + 8M sensitivity, "
                     "Model2Vec static pretrained encoders) are reported same-batch.")
    if p1["passed"] and p2["passed"]:
        tier = "run-through"
    elif p1["passed"]:
        tier = ("Civil single-dataset confirmation significant (P1"
                + ("+P3" if p3["passed"] else "")
                + "+P4) — campaign-level: single-point significant, not replicated "
                  "(idea-level suggestive, V3 §4.5; P2 not met); NOT run-through")
    else:
        v = p1["values"]
        if v["ci_low"] <= 0:
            tier = "P1 FAIL (CI includes 0): idea not validated on the test task (V3 §4.5 full-negative branch)"
        elif v["delta_toxicity_pr_auc"] < max(MIN_EFFECT, v["mde80"]):
            tier = "P1 FAIL (CI>0 but Δ < max(0.01, MDE80)): confirmed small effect (DS tier); not P1"
        else:
            tier = "P1 FAIL (guardrail breach)"
    return {
        "P1": p1, "P2": p2, "P3": p3, "P4": p4, "tier": tier,
        "B_emb_reference": bembl_ref,
        "strong_run_through_available": strong_available,
        "strong_run_through_reason": strong_reason,
        "nested_replication_pending": True,
        "nested_replication_note": "lexical control feature selection is non-nested (full train OOF MI); per DECISIONS_R4 this lowers/pends any L-tier claim",
    }


# --------------------------------------------------------------------------
# dry run
# --------------------------------------------------------------------------
def run_dry_run(args) -> dict:
    t_all = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    def check(name: str, passed: bool, detail=None):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})
        log(f"  [dry-run] {name}: {'PASS' if passed else 'FAIL'}" + (f" — {detail}" if detail else ""))
        if not passed:
            raise ConfirmError(f"dry-run check failed: {name} ({detail})")

    log("Civil test confirmation DRY RUN (no test label parse, no ledger, no result write)")
    frozen = cmf.validate_freeze(FREEZE_PATH, verify_files=True)
    freeze = json.loads(FREEZE_PATH.read_text())
    check("freeze_valid", True, {k: frozen[k] for k in (
        "freeze_hash", "method_hash", "candidate_component_hash", "candidate_thresholds_hash",
        "signed_by", "signed_ts", "test_sha256")})
    check("scope_commit_present", freeze["scope"]["annex_civil_v1_1_scope_exemption_commit"] is not None,
          freeze["scope"]["annex_civil_v1_1_scope_exemption_commit"])

    signed_dt = _parse_iso(freeze["coordinator_signature"]["ts"])
    now = datetime.now(timezone.utc)
    elapsed_s = (now - signed_dt).total_seconds()
    remaining = max(0.0, BUFFER_MINUTES * 60 - elapsed_s)
    check("buffer_info", True, {"signed_ts": freeze["coordinator_signature"]["ts"],
                                "elapsed_s": round(elapsed_s, 1),
                                "required_s": BUFFER_MINUTES * 60,
                                "remaining_s_until_allowed_read": round(remaining, 1)})

    check("test_file_exists", TEST_FILE.exists(), str(TEST_FILE))
    check("test_size", TEST_FILE.stat().st_size == freeze["data_fingerprints"]["test"]["bytes"],
          {"bytes": TEST_FILE.stat().st_size})
    got_sha = ch.sha256_file(TEST_FILE)
    check("test_sha256_bytes_locked", got_sha == freeze["data_fingerprints"]["test"]["sha256"]
          == cmf.TEST_SHA256, got_sha)
    reg = _load_bemb_registry(freeze)
    check("bemb_registry_valid", True, {
        "registry_hash": reg["registry_hash"], "primary_model": reg["primary_model"],
        "sensitivity_model": reg["sensitivity_model"],
        "supersedes_freeze_bemb_entry": reg["supersession"]["freeze_v1_1_bemb_entry"]["status"]})
    ded = load_dedup_registry(freeze)
    check("dedup_registry", True, {
        "raw_rows": int(len(ded["keep"])), "removed": int((~ded["keep"]).sum()),
        "rows_after_dedup": int(ded["keep"].sum()),
        "removed_rate": ded["meta"]["test_removed_rate"],
        "label_free": ded["meta"]["labels_read_for_dedup"] is False})

    entries = civil_ledger_entries()
    check("ledger_budget_free", len(entries) == 0, {"civil_entries": len(entries), "path": str(LEDGER_PATH)})
    check("result_absent", not RESULT_PATH.exists(), str(RESULT_PATH))
    check("manifest_absent", not MANIFEST.exists(), str(MANIFEST))

    assets = load_train_assets(freeze)
    check("train_labels_oof_align", True, {"train_rows": int(len(assets["text_tr"])),
                                           "val_rows": int(len(assets["y_va"]))})
    block_tr, block_va = load_semantic_blocks(freeze)
    check("semantic_block_columns", block_tr.shape[1] == 57 and block_va.shape[1] == 57
          and list(block_tr.columns) == list(freeze["semantic"]["tree_columns"]),
          {"n_tree_columns": int(block_tr.shape[1])})

    # base recipe replay on val
    t0 = time.time()
    val_replay = civil_oof.fit_predict(assets["text_tr"], assets["y7_tr"], assets["text_va"],
                                       alpha=3e-6).astype(np.float64)
    diff_base = float(np.max(np.abs(val_replay - np.load(CACHE / "val_prob_charword_sgd.npy"))))
    check("base_val_replay_exact", diff_base <= 1e-6, {
        "max_abs_diff_vs_cached_val_prob7": diff_base, "runtime_s": round(time.time() - t0, 1)})

    # candidate seeds reproduction on val
    fit_arrays = np.load(cx.STATE_DIR / "fit_arrays.npz")
    for s in (42, 43, 44):
        t0 = time.time()
        stage = fit_stage(_stage_config(freeze, s), block_tr, assets["y_tr_primary"], assets["oof_logits"])
        _, pv = stage.predict_components(block_va, assets["val_logits"])
        ref = fit_arrays[f"semantic_s{s}"].astype(np.float64)
        diff = float(np.max(np.abs(pv - ref)))
        check(f"candidate_seed{s}_val_reproduction", diff <= 1e-5, {
            "max_abs_diff_vs_discovery_val_prob": diff, "runtime_s": round(time.time() - t0, 1)})

    # lexical control reproduction on val
    t0 = time.time()
    lex_frames, lex_meta = build_lexical_frames(
        freeze, assets["text_tr"], assets["y_tr_primary"], assets["oof_prob"], {"val": assets["text_va"]})
    lex_cfg = dict(freeze["controls"]["p3b_lexical_control"]["residual_config"])
    stage = fit_stage(lex_cfg, lex_frames["train"], assets["y_tr_primary"], assets["oof_logits"])
    _, pv = stage.predict_components(lex_frames["val"], assets["val_logits"])
    diff_lex = float(np.max(np.abs(pv - fit_arrays["lexical"].astype(np.float64))))
    check("lexical_val_reproduction", diff_lex <= 1e-4, {
        "max_abs_diff_vs_discovery_val_prob": diff_lex,
        "selected_features_match_freeze": lex_meta["selected_features_match_freeze"],
        "runtime_s": round(time.time() - t0, 1)})

    # placebo seed 42 reproduction on val
    t0 = time.time()
    stage = fit_stage(_stage_config(freeze, 42), _shuffle_df(block_tr, 42),
                      assets["y_tr_primary"], assets["oof_logits"])
    _, pv = stage.predict_components(_shuffle_df(block_va, 1042), assets["val_logits"])
    diff_pl = float(np.max(np.abs(pv - fit_arrays["placebo_42"].astype(np.float64))))
    check("placebo_seed42_val_reproduction", diff_pl <= 1e-5, {
        "max_abs_diff_vs_discovery_val_prob": diff_pl, "runtime_s": round(time.time() - t0, 1)})

    # B_emb scoring path reproduction on val for both frozen encoders
    for key in (reg["primary_model"], reg["sensitivity_model"]):
        if key is None:
            continue
        t0 = time.time()
        tmp_out = STATE_DIR / f"_dryrun_bemb_{key}_val_prob.npy"
        bev = _score_bemb_model(reg, key, CACHE / "validation_dedup.parquet", tmp_out).astype(np.float64)
        ref_bemb = np.load(ROOT / reg["models"][key]["val_prob_file"]).astype(np.float64)
        diff_bemb = float(np.max(np.abs(bev - ref_bemb)))
        tmp_out.unlink()
        check(f"B_emb_{key}_val_replay_exact", diff_bemb <= 1e-6, {
            "max_abs_diff_vs_cached_val_prob_bemb": diff_bemb,
            "runtime_s": round(time.time() - t0, 1)})

    # evaluation engine smoke on a 2500-row val slice (B=5000, seed 20261220)
    t0 = time.time()
    slice_n = min(2500, len(assets["y_va"]))
    ys = assets["y_va"][:slice_n]
    ps = fit_arrays["semantic_s42"].astype(np.float64)[:slice_n]
    pb = assets["val_prob"][:slice_n]
    thr_c = np.asarray(freeze["candidate"]["models"]["42"]["thresholds_primary"], dtype=np.float64)
    thr_b = np.asarray(freeze["base"]["thresholds_primary"], dtype=np.float64)
    tox_smoke = paired_tox(ys, ps, pb, thr_c, thr_b)
    four_smoke = paired_4task(ys, ps, pb, thr_c, thr_b, metrics=FAST_METRICS, primary="macro_f1")
    check("eval_engine_smoke_B5000", bool(np.isfinite(tox_smoke["delta"]["mAP"])
                                          and np.isfinite(four_smoke["delta"]["macro_f1"])), {
        "slice_rows": slice_n, "tox_ap_delta_smoke": float(tox_smoke["delta"]["mAP"]),
        "runtime_s": round(time.time() - t0, 1)})

    marker = {
        "schema": "campaign2.civil.test_confirm.dry_run.v1_1",
        "created_utc": _utc_now(),
        "freeze_hash": freeze["freeze_hash"],
        "method_hash": freeze["method_hash"],
        "candidate_hash": freeze["candidate"]["component_hash"],
        "test_sha256": freeze["data_fingerprints"]["test"]["sha256"],
        "checks": checks,
        "test_labels_parsed": False,
        "ledger_appended": False,
        "result_written": False,
        "runtime_s": round(time.time() - t_all, 1),
    }
    _json_dump(DRY_RUN_MARKER, marker)
    log(f"DRY RUN PASSED in {marker['runtime_s']}s -> {DRY_RUN_MARKER}")
    return marker


# --------------------------------------------------------------------------
# execute
# --------------------------------------------------------------------------
def run_execute(args) -> dict:
    t_all = time.time()
    log("Civil test confirmation EXECUTE (freeze v1.1)")
    frozen = cmf.validate_freeze(FREEZE_PATH, verify_files=True)
    freeze = json.loads(FREEZE_PATH.read_text())
    if not DRY_RUN_MARKER.exists():
        raise ConfirmError("dry-run marker missing; run --dry-run first")
    marker = json.loads(DRY_RUN_MARKER.read_text())
    if marker.get("freeze_hash") != freeze["freeze_hash"] or marker.get("test_sha256") != cmf.TEST_SHA256:
        raise ConfirmError("dry-run marker does not match current freeze/test")
    if RESULT_PATH.exists():
        raise ConfirmError(f"confirmation result already exists (refusing re-execute): {RESULT_PATH}")

    signed_dt = _parse_iso(freeze["coordinator_signature"]["ts"])
    elapsed = (datetime.now(timezone.utc) - signed_dt).total_seconds()
    if elapsed < BUFFER_MINUTES * 60 and not args.allow_early_read:
        raise ConfirmError(
            f"sign->read buffer not elapsed: {elapsed:.0f}s < {BUFFER_MINUTES * 60}s "
            f"(remaining {BUFFER_MINUTES * 60 - elapsed:.0f}s); protocol §6.5 requires >=60min wall-clock")
    log(f"freeze signed {freeze['coordinator_signature']['ts']}; sign->read elapsed {elapsed/60:.1f} min")

    test_assets, gate_meta = read_test_with_gate(freeze, frozen)
    test_text, test_y7, test_y_primary = test_assets["text"], test_assets["y7"], test_assets["y_primary"]
    keep = test_assets["keep"]
    assets = load_train_assets(freeze)

    t0 = time.time()
    audit = audit_test(test_text, test_y7, assets["text_tr"], assets["text_va"], keep,
                       test_assets["dedup_meta"])
    masks = test_masks(test_text, audit, keep)
    log(f"test audit done ({round(time.time()-t0,1)}s): raw={audit['rows_raw']} "
        f"primary={audit['rows_primary_analysis_after_dedup']} "
        f"dedup_removed={audit['exact_duplicates']['removed_rows_matching_train200k']} "
        f"rate={audit['exact_duplicates']['removed_rate']}")

    preds = compute_predictions(freeze, assets, test_assets)
    evals = run_evaluation(freeze, test_y_primary, preds, masks, test_y7)
    gates = _gate_summary(freeze, evals)

    ledger_entries = civil_ledger_entries()
    read_ts = ledger_entries[0].get("timestamp_utc") if ledger_entries else None
    sign_to_read_s = (float((_parse_iso(read_ts) - signed_dt).total_seconds())
                      if read_ts else float(elapsed))
    ded = freeze["data_fingerprints"]["test"]["pre_read_dedup"]
    result = {
        "schema": "campaign2.civil.test_confirm.v1",
        "generated_utc": _utc_now(),
        "dataset": "civil_comments",
        "freeze": {
            "path": "results/campaign2/civil_method_freeze.json",
            "schema": freeze["schema"],
            "freeze_hash": freeze["freeze_hash"],
            "method_hash": freeze["method_hash"],
            "candidate_component_hash": freeze["candidate"]["component_hash"],
            "candidate_thresholds_hash": freeze["candidate"]["thresholds_hash"],
            "base_id": freeze["base"]["id"],
            "base_thresholds_hash_primary": freeze["base"]["thresholds_hash_primary"],
            "signed_by": freeze["coordinator_signature"]["signed_by"],
            "signed_ts": freeze["coordinator_signature"]["ts"],
            "supersedes": freeze.get("supersedes"),
            "scope_exemption_commit": freeze["scope"]["annex_civil_v1_1_scope_exemption_commit"],
        },
        "test_read": {
            "ledger_path": "results/campaign2/civil_test_ledger.jsonl",
            "ledger_entries": ledger_entries,
            "entries_civil": len(ledger_entries),
            "budget_max": 1,
            "test_sha256": freeze["data_fingerprints"]["test"]["sha256"],
            "test_bytes": freeze["data_fingerprints"]["test"]["bytes"],
            "test_rows_raw": int(len(test_text)),
            "test_dedup_removed_rows": int(ded["test_rows_removed"]),
            "test_dedup_removed_rate": float(ded["test_removed_rate"]),
            "test_rows_primary_analysis": int(keep.sum()),
            "test_dedup_text_sha256": ded["dedup_text_parquet_sha256"],
            "test_dedup_keep_mask_sha256": ded["keep_mask_sha256"],
            "test_dedup_rule": ded["rule"],
            "resumed_from_checkpoint": bool(test_assets.get("resumed")),
            "recovered_after_ledger": bool(test_assets.get("recovered_after_ledger")),
            "sign_to_read_seconds": round(sign_to_read_s, 1),
            "sign_to_read_minutes": round(sign_to_read_s / 60.0, 2),
            "buffer_required_minutes": BUFFER_MINUTES,
            "early_read_flag_used": bool(args.allow_early_read),
        },
        "audit": audit,
        "bemb_reference_freeze": evals["bemb_registry"],
        "models_frozen_thresholds": {
            "base": freeze["base"]["thresholds_primary"],
            "candidate_seed42": freeze["candidate"]["models"]["42"]["thresholds_primary"],
            "candidate_seed43": freeze["candidate"]["models"]["43"]["thresholds_primary"],
            "candidate_seed44": freeze["candidate"]["models"]["44"]["thresholds_primary"],
            "lexical_control": freeze["controls"]["p3b_lexical_control"]["thresholds_primary"],
            "B_emb_primary_32M": evals["bemb_registry"]["primary_config"]["thresholds_primary"],
            "B_emb_sensitivity_8M": (evals["bemb_registry"]["sensitivity_config"] or {}).get("thresholds_primary"),
            "placebo": {s: v["thresholds_primary"]
                        for s, v in freeze["controls"]["p3c_placebo"]["thresholds_by_seed"].items()},
            "note": "all thresholds frozen from discovery val; none re-selected on test",
        },
        "evaluation": {
            "bootstrap": {"B": B_BOOT, "seed": BOOT_SEED, "shared_resamples": True,
                          "unit": "row (comment; no user IDs)", "ci": "percentile 95%",
                          "mde80": "2.8 * SE_delta",
                          "engine": "agentxgb.evaluation.paired_delta_multilabel"},
            "primary_analysis_rows": evals["n_eval"],
            "comparisons": evals["comparisons"],
            "per_task_candidate_vs_base": evals["per_task_candidate_vs_base"],
            "models_point": evals["models_point"],
            "sensitivity": evals["sensitivity"],
        },
        "gates": gates,
        "disclosures": [
            "Scope: fit domain = train200k (native train shard 0 stratified sample); annex-civil-v1.1 scope exemption approved in DECISIONS_T2 §2.1 (commit 248a15b, committed before this freeze); full 1.8M train refit not performed; shard 1 not downloaded; Δ may differ at full train.",
            "Pre-read label-free test dedup per DECISIONS_T2 §2.2: 768/97,320 rows removed (0.7891%; 463 unique normalized texts) matching train200k; primary analysis n=96,552; raw full-test sensitivity reported.",
            "B_emb reference lines evaluated same-batch (real pretrained frozen Model2Vec static encoders; non-transformer token-lookup inference): potion-base-32M primary (val tox AP 0.5628, C=10) and potion-base-8M sensitivity (val tox AP 0.4911, C=1); C2 finalized both at ~20:35-20:38 CST, superseding the preliminary 8M-only snapshot captured in freeze v1.1; the finalized spec is sealed pre-read in results/campaign2/civil_bemb_test_freeze.json (companion registry, verified hashes) and does not alter the frozen candidate.",
            "B_tfidf_xgb baseline missing (not run by C2); strongest-classic identity limited to the 7 evaluated baselines (已运行家族); risk disclosed.",
            "C3 stronger lexical control (resid_C) evaluated on val only (c4_semantic - resid_C +0.00902 [+0.00653,+0.01162]); test batch uses pre-registered C4 lexical control; C3 same-support random not evaluated on test (val-only -0.00093).",
            "lexical control feature selection non-nested (full train OOF MI); nested replication pending (lowers/pends any L-tier claim).",
            "base_margin mismatch: train OOF from 133,333-row folds vs full 200k base for val/test.",
            "placebo seeds: 3 (42,43,44); thresholds frozen from val; train shuffle seed ps, dedup-test shuffle seed ps+2000.",
            "identity_attack bias (annex B §6.2): C3 predicates are composition/context-based, not identity-term-only; C3 val subgroup analysis showed FPR increase in sexual-orientation subgroup (descriptive); no subgroup claim on test.",
            "severe_toxicity has 0 val positives (excluded from macro); threat/sexual_explicit ~200 val positives are descriptive only; crowd-annotator fraction binarised at 0.5.",
            "no user/author ID: entity-level overlap unobservable; row-level bootstrap assumed; near-duplicate MinHash not run on test (exact dedup run pre-read and verified post-read).",
            "freeze v1_1 B_emb entry superseded before test read by companion B_emb registry (C2 finalized two encoders and overwrote preliminary 8M artifacts after freeze); candidate freeze hash unchanged.",
            "harness bugfixes after freeze v1.1 (same freeze hash, zero test labels read): (i) confirmation executor stopped calling civil_bemb.score_parquet (C2 helper had a .npy.tmp filename bug) and scores B_emb self-contained from the frozen encoder/params; (ii) freeze validator no longer enforces stale B_emb fingerprints (companion registry enforces frozen B_emb artifacts); recorded in report with old/new script SHA values.",
            "freeze v1_1 supersedes never-used v1 freeze (signed 2026-12-20T12:24:32Z, hash f597d162...; superseded pre-read to incorporate DECISIONS_T2 §2.2 dedup registry, scope commit 248a15b, and ready B_emb line; zero test labels read before supersession).",
            "test labels parsed 1/1 after ledger append; ledger records raw sha + dedup artifact sha + dedup rows N; checkpointed execution; no threshold/feature/criterion changes after freeze.",
        ],
        "checkpoint": {
            "state_dir": ".cache/campaign2/civil_test_confirm/",
            "manifest_present": bool(MANIFEST.exists()),
            "resumed": bool(test_assets.get("resumed")),
        },
        "versions": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__,
            "xgboost": __import__("xgboost").__version__,
        },
        "runtime_s": round(time.time() - t_all, 1),
    }
    _json_dump(RESULT_PATH, result)
    log(f"wrote confirmation result -> {RESULT_PATH} ({result['runtime_s']}s)")
    log(f"P1 passed={gates['P1']['passed']} | P3 passed={gates['P3']['passed']} | "
        f"P4 passed={gates['P4']['passed']} | tier={gates['tier']}")
    return result


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--allow-early-read", action="store_true",
                    help="override the >=60min sign->read buffer (protocol deviation; do not use)")
    ap.add_argument("--freeze", default=str(FREEZE_PATH))
    args = ap.parse_args(argv)
    if args.dry_run and args.execute:
        raise SystemExit("choose --dry-run or --execute")
    if args.dry_run:
        return run_dry_run(args)
    if args.execute:
        return run_execute(args)
    ap.print_help()
    return {}


if __name__ == "__main__":
    main()
