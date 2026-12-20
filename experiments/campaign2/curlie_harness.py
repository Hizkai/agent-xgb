"""Phase 2 Round 2 — Curlie harness (C4): data gate, baseline family, residual
stage + rule layer interfaces, freeze/ledger validation, checkpointed
confirmation path, and a test-free dry run.

    uv run python -m experiments.campaign2.curlie_harness dry-run
    uv run python -m experiments.campaign2.curlie_harness ledger-status
    uv run python -m experiments.campaign2.curlie_harness validate-freeze \
        --freeze results/campaign2/curlie_method_freeze.json

Annex: ``docs/campaign2/annex_curlie.md`` (annex-curlie-v1).  Key contract:

* Discovery code can only read ``train`` and ``validation`` via
  :func:`load_curlie_split` / :func:`load_curlie_discovery`; asking for
  ``"test"`` raises :class:`TestAccessError`.  The ONLY function that reads
  test labels is :func:`read_test_with_gate`, which requires a valid frozen
  method file (``results/campaign2/curlie_method_freeze.json`` schema),
  validates the locked test fingerprint, and atomically appends a ledger
  entry to ``results/campaign2_test_ledger.jsonl`` **before** parsing labels
  (budget 1 for the whole campaign).
* Baseline family per annex §4 (14 OvR binary labels, same normalization /
  threshold policy): B_maj, B_char, B_word, B_charword, B_tfidf_xgb,
  B_struct, B_emb (approximate frozen-embedding reference line:
  char TF-IDF -> TruncatedSVD -> LR, explicitly labelled; no
  sentence-transformers dependency).  When C2's ``curlie_baselines`` module
  is importable its feature/LR helpers are delegated to, and an existing
  ``results/campaign2/curlie_baselines.json`` report can be adopted without
  refitting.
* Candidate interfaces: :class:`ResidualStage` (base_margin = fold-local
  logit(base_oof); XGB fitted only on semantic columns <= 60 + a few
  interactions), :class:`RuleLayer` (rare precise tags with support < 30 get
  an audited logit bias / score floor and are NOT fed to tree features),
  method / candidate hashing, selection counter, method-freeze builder.
* Gate judges: :func:`judge_p1` / :func:`judge_acceptance` per annex §7/§8.3.
* :func:`run_dry_run` exercises load (train/val sample only) -> baseline fit
  -> thresholds -> evaluation -> paired bootstrap ΔCI -> residual stage +
  rule layer -> gate judgement -> freeze build/validate -> JSON.  It never
  opens the test parquet and never appends to the real ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import re
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
import xgboost as xgb
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation as ev
from experiments.campaign2.harness import to_jsonable

ROOT = Path(__file__).resolve().parents[2]
CURLIE_DIR = ROOT / ".cache" / "campaign2" / "curlie"
RESULTS_DIR = ROOT / "results" / "campaign2"
LEDGER_PATH = ROOT / "results" / "campaign2_test_ledger.jsonl"
FREEZE_PATH = RESULTS_DIR / "curlie_method_freeze.json"
C2_BASELINES_JSON = RESULTS_DIR / "curlie_baselines.json"
DRYRUN_DIR = ROOT / ".cache" / "campaign2" / "curlie_dryrun"
DRYRUN_OUT = RESULTS_DIR / "curlie_harness_dryrun.json"

HARNESS_VERSION = "curlie_harness.r2"

LABEL_NAMES = [
    "Arts", "Business", "Computers", "Games", "Health", "Home",
    "Kids and Teens", "News", "Recreation", "Reference", "Science",
    "Shopping", "Society", "Sports",
]
N_LABELS = 14

# annex §1.1 fingerprints (sha256[:16] for train/val; full sha for locked test)
EXPECTED_SHA256_PREFIX16 = {
    "train": "9973792d9b592814",
    "validation": "0096b4fb4ec36f7a",
    "test": "554062ff0661841d",
}
EXPECTED_TEST_SHA256 = (
    "554062ff0661841d8a5170d1fb4cf512d289e2b634a9eace76e760899ff747a7"
)
EXPECTED_FULL_SHA256 = {
    "train": "9973792d9b59281436b4079cf9d87c104d0d4e93b7f7edf12a6c0fe4e04d8def",
    "validation": "0096b4fb4ec36f7ade9dc484efc37758f9d8952e77465b2ee785584c1fe4d5b8",
    "test": EXPECTED_TEST_SHA256,
}

LEDGER_SCHEMA = "campaign2.test_ledger.v1"
FREEZE_SCHEMA = "campaign2.curlie.method_freeze.v1"
CONFIRM_SCHEMA = "campaign2.curlie.confirmation.v1"
DRYRUN_SCHEMA = "campaign2.curlie.dryrun.v1"
DEFAULT_TEST_BUDGET = 1

BASELINE_IDS = (
    "B_maj", "B_char", "B_word", "B_charword", "B_tfidf_xgb", "B_struct", "B_emb",
)
CLASSIC_BASELINE_IDS = tuple(m for m in BASELINE_IDS if m != "B_emb")
# tie-break for "strongest classic baseline" (annex §4: higher val macro-F1,
# ties -> simpler features / fewer parameters)
SIMPLICITY_ORDER = {
    "B_maj": 0, "B_struct": 1, "B_char": 2, "B_word": 3,
    "B_charword": 4, "B_tfidf_xgb": 5,
}


# --------------------------------------------------------------------------
# exceptions / hashing / basic utils
# --------------------------------------------------------------------------
class HarnessError(RuntimeError):
    """Base error for Curlie harness contract violations."""


class TestAccessError(HarnessError):
    """Raised when discovery code attempts to touch the pristine test split."""


class FingerprintError(HarnessError):
    """Raised when a file sha256 does not match the registered fingerprint."""


class FreezeError(HarnessError):
    """Raised when a method freeze file is missing / invalid."""


class LedgerError(HarnessError):
    """Raised when the test read ledger is malformed or over budget."""


class BudgetError(HarnessError):
    """Raised when semantic column / interaction budgets are exceeded."""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def normalize_domain(s: str) -> str:
    """Annex §1.1 normalization: lowercase; strip leading 'www.'."""
    d = str(s).strip().lower()
    if d.startswith("www."):
        d = d[4:]
    return d


def labels_to_matrix(labels) -> tuple[np.ndarray, np.ndarray]:
    """Curlie labels (list[int] 0..13) -> (n,14) int8 matrix + primary label."""
    n = len(labels)
    y = np.zeros((n, N_LABELS), dtype=np.int8)
    y_single = np.full(n, -1, dtype=np.int64)
    for i, labs in enumerate(labels):
        if isinstance(labs, (str, bytes)):
            raise ValueError(f"row {i}: labels must be a sequence of ints, got str")
        vals = [int(v) for v in list(labs)]
        if not vals:
            continue
        for v in vals:
            if v < 0 or v >= N_LABELS:
                raise ValueError(f"row {i}: label {v} outside 0..{N_LABELS - 1}")
            y[i, v] = 1
        y_single[i] = vals[0]
    return y, y_single


# --------------------------------------------------------------------------
# dataset containers and discovery loaders (test is physically blocked)
# --------------------------------------------------------------------------
@dataclass
class CurlieSplit:
    name: str
    domains: np.ndarray
    y: np.ndarray | None = None
    y_single: np.ndarray | None = None
    sha256: str = ""
    sha256_prefix16: str = ""
    ledger_entry: dict | None = None
    sample_meta: dict | None = None

    @property
    def n_rows(self) -> int:
        return int(len(self.domains))

    @property
    def n_labels(self) -> int:
        return int(self.y.shape[1]) if self.y is not None else N_LABELS

    def class_counts(self) -> dict[str, int]:
        if self.y is None:
            return {}
        return {LABEL_NAMES[j]: int(self.y[:, j].sum()) for j in range(self.y.shape[1])}


def _curlie_path(split: str, data_dir: Path | str | None = None) -> Path:
    base = Path(data_dir) if data_dir is not None else CURLIE_DIR
    return base / f"{split}.parquet"


def verify_file_fingerprint(
    path: Path | str,
    expected_prefix16: str | None = None,
    expected_full: str | None = None,
) -> str:
    sha = sha256_file(path)
    if expected_full is not None and sha != expected_full:
        raise FingerprintError(
            f"{path}: sha256 {sha} != expected full {expected_full}")
    if expected_prefix16 is not None and not sha.startswith(expected_prefix16):
        raise FingerprintError(
            f"{path}: sha256[:16] {sha[:16]} != expected {expected_prefix16}")
    return sha


def load_curlie_split(
    split: str,
    data_dir: Path | str | None = None,
    verify: bool = True,
) -> CurlieSplit:
    """Load train/validation.  Requesting the pristine test split always raises.

    The Curlie test labels are locked; confirmation code must go through
    :func:`read_test_with_gate` (freeze + hash + ledger first).
    """
    if split == "test":
        raise TestAccessError(
            "Curlie test split is pristine: discovery code must not read it. "
            "Use read_test_with_gate() with a signed method freeze and ledger budget."
        )
    if split not in ("train", "validation"):
        raise ValueError(f"unknown split {split!r}; discovery supports train / validation")
    path = _curlie_path(split, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"missing Curlie split file: {path}")
    sha = verify_file_fingerprint(
        path,
        expected_prefix16=EXPECTED_SHA256_PREFIX16[split] if verify else None,
    )
    df = pd.read_parquet(path, columns=["domain", "labels"])
    domains = df["domain"].astype(str).map(normalize_domain).to_numpy()
    y, y_single = labels_to_matrix(df["labels"])
    return CurlieSplit(
        name=split, domains=domains, y=y, y_single=y_single,
        sha256=sha, sha256_prefix16=sha[:16],
    )


def load_curlie_discovery(
    data_dir: Path | str | None = None, verify: bool = True,
) -> dict[str, CurlieSplit]:
    return {
        "train": load_curlie_split("train", data_dir=data_dir, verify=verify),
        "validation": load_curlie_split("validation", data_dir=data_dir, verify=verify),
    }


def sample_curlie_split(
    split: CurlieSplit, n_per_class: int = 40, seed: int = SEED,
) -> CurlieSplit:
    """Deterministic per-class-positive sample (for dry runs / tests only)."""
    if split.y is None:
        raise TestAccessError("cannot sample a split without labels")
    if n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")
    rng = np.random.default_rng(seed)
    selected: set[int] = set()
    for j in range(split.y.shape[1]):
        pos = np.where(split.y[:, j] == 1)[0]
        if pos.size:
            take = min(int(n_per_class), int(pos.size))
            selected.update(int(x) for x in rng.choice(pos, size=take, replace=False))
    idx = np.array(sorted(selected), dtype=np.int64)
    meta = {
        "parent_split": split.name,
        "parent_n_rows": split.n_rows,
        "n_per_class": int(n_per_class),
        "seed": int(seed),
        "sampled_rows": int(idx.size),
        "class_counts": {
            LABEL_NAMES[j]: int(split.y[idx, j].sum()) for j in range(split.y.shape[1])
        },
    }
    return CurlieSplit(
        name=split.name, domains=split.domains[idx], y=split.y[idx],
        y_single=split.y_single[idx], sha256=split.sha256,
        sha256_prefix16=split.sha256_prefix16, sample_meta=meta,
    )


# --------------------------------------------------------------------------
# pristine-test ledger (budget = 1)
# --------------------------------------------------------------------------
def read_ledger(ledger_path: Path | str = LEDGER_PATH) -> list[dict]:
    p = Path(ledger_path)
    if not p.exists():
        return []
    entries = []
    for i, line in enumerate(p.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{p}:{i}: malformed ledger line: {exc}") from exc
        if not isinstance(entry, dict):
            raise LedgerError(f"{p}:{i}: ledger entry must be a JSON object")
        entries.append(entry)
    return entries


def ledger_count(ledger_path: Path | str = LEDGER_PATH, dataset: str = "curlie") -> int:
    return sum(1 for e in read_ledger(ledger_path) if e.get("dataset") == dataset)


def append_ledger_entry(ledger_path: Path | str, entry: dict) -> None:
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(to_jsonable(entry), ensure_ascii=False, sort_keys=True) + "\n"
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------
# method hashes / selection counter / method freeze schema + validation
# --------------------------------------------------------------------------
def default_method_spec() -> dict:
    """Method-version config (annex §5): engine + interface + budget +
    threshold policy + model-head hyperparameter strategy + seeds.  Does NOT
    include dataset-specific tag lists (those are hashed in the candidate)."""
    return {
        "schema": "campaign2.curlie.method.v1",
        "architecture": "agent+xgb semantic residual stage + rule layer "
                        "(ARCHITECTURE_V2 design A/B/C)",
        "growth_engine": "campaign2 semantic taxonomy v1 (C3)",
        "feature_interface": {
            "base_margin": "logit(base_oof) fold-local",
            "semantic_max_cols": 60,
            "rare_tag_support_lt": 30,
            "rare_tag_path": "rule_layer_only",
            "residual_xgb": {
                "n_estimators": 200, "max_depth": 4, "learning_rate": 0.05,
                "subsample": 0.8, "colsample_bytree": 0.8,
                "min_child_weight": 5.0, "reg_lambda": 1.0,
                "tree_method": "hist",
            },
        },
        "budget": {
            "semantic_columns_max": 60,
            "interactions_max": 12,
            "rare_tag_support_lt": 30,
            "llm_proposals_per_round_max": 6,
        },
        "threshold_policy": {
            "grid": [round(float(x), 2) for x in ev.THRESHOLD_GRID],
            "per_class_max_f1": True,
            "ties": "smallest_threshold",
            "selected_on": "validation",
            "frozen_before_test": True,
        },
        "model_head": {
            "estimator": "xgboost",
            "ovr_binary": True,
            "base_margin": True,
            "seed_set": [42, 43, 44],
        },
        "seeds": {
            "model_seeds": [42, 43, 44],
            "fold_seed": SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_B_discovery": 2000,
            "bootstrap_B_confirm": 5000,
        },
    }


def compute_method_hash(method_spec: dict | None = None) -> str:
    return sha256_canonical(method_spec or default_method_spec())


def compute_component_hash(component: dict) -> str:
    payload = {k: v for k, v in component.items() if k != "component_hash"}
    return sha256_canonical(payload)


def default_data_fingerprints() -> dict:
    return {
        split: {
            "sha256_prefix16": EXPECTED_SHA256_PREFIX16[split],
            "sha256": EXPECTED_FULL_SHA256[split],
            "path": str(_curlie_path(split).relative_to(ROOT)),
        }
        for split in ("train", "validation", "test")
    }


class SelectionCounter:
    """Transparent selection / comparison counts for winner's-curse disclosure."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {
            "feature_sets_compared": 0,
            "configs_compared": 0,
            "architecture_versions": 0,
            "candidate_rounds": 0,
            "baseline_models_fit": 0,
            "baseline_configs_fit": 0,
            "residual_configs_fit": 0,
            "rule_specs_evaluated": 0,
        }
        self.events: list[dict] = []

    def record(self, kind: str, n: int = 1, detail: dict | None = None) -> None:
        if kind not in self.counts:
            self.counts[kind] = 0
        self.counts[kind] = int(self.counts[kind]) + int(n)
        self.events.append({"kind": kind, "n": int(n), "detail": detail or {}})

    def to_dict(self) -> dict:
        return {"counts": dict(self.counts), "events": list(self.events)}


def build_method_freeze(
    *,
    candidate: dict,
    strongest_classic_baseline: dict,
    method: dict | None = None,
    data_fingerprints: dict | None = None,
    selection_count: dict | None = None,
    controls: dict | None = None,
    reference_line_B_emb: dict | None = None,
    branches: list | None = None,
    thresholds_registry: dict | None = None,
    signoff: dict | None = None,
    created_utc: str | None = None,
) -> dict:
    """Build a canonical ``curlie_method_freeze`` dict with computed hashes."""
    method = method or default_method_spec()
    method_hash = compute_method_hash(method)
    cand = dict(candidate)
    if "thresholds" in cand and cand["thresholds"] is not None:
        th = np.asarray(cand["thresholds"], dtype=np.float64)
        if th.shape != (N_LABELS,):
            raise FreezeError(f"candidate thresholds must have shape ({N_LABELS},)")
        h = ev.threshold_vector_hash(th)
        if "thresholds_hash" in cand and cand["thresholds_hash"] != h:
            raise FreezeError("candidate thresholds_hash does not match thresholds")
        cand["thresholds"] = [float(x) for x in th]
        cand["thresholds_hash"] = h
    cand["component_hash"] = compute_component_hash(cand)

    base = dict(strongest_classic_baseline)
    if not base.get("id") and not base.get("name"):
        raise FreezeError("strongest_classic_baseline needs 'id' or 'name'")
    for key in ("thresholds", "thresholds_hash"):
        if key not in base:
            raise FreezeError(f"strongest_classic_baseline missing {key!r}")
    thb = np.asarray(base["thresholds"], dtype=np.float64)
    if thb.shape != (N_LABELS,):
        raise FreezeError(f"baseline thresholds must have shape ({N_LABELS},)")
    hb = ev.threshold_vector_hash(thb)
    if base["thresholds_hash"] != hb:
        raise FreezeError("baseline thresholds_hash does not match thresholds")
    base["thresholds"] = [float(x) for x in thb]

    reg = {}
    for name, item in (thresholds_registry or {}).items():
        item = dict(item)
        th = np.asarray(item["thresholds"], dtype=np.float64)
        if th.shape != (N_LABELS,):
            raise FreezeError(f"thresholds_registry[{name}] must have {N_LABELS} thresholds")
        h = ev.threshold_vector_hash(th)
        if "thresholds_hash" in item and item["thresholds_hash"] != h:
            raise FreezeError(f"thresholds_registry[{name}] hash mismatch")
        item["thresholds"] = [float(x) for x in th]
        item["thresholds_hash"] = h
        reg[str(name)] = item

    freeze = {
        "schema": FREEZE_SCHEMA,
        "dataset": "curlie",
        "created_utc": created_utc or now_utc(),
        "method": method,
        "method_hash": method_hash,
        "candidate": cand,
        "strongest_classic_baseline": base,
        "controls": controls or {},
        "reference_line_B_emb": reference_line_B_emb or {},
        "thresholds_registry": reg,
        "selection_count": selection_count or {},
        "branches": branches or [],
        "data_fingerprints": data_fingerprints or default_data_fingerprints(),
        "signoff": signoff,
    }
    return freeze


def write_method_freeze(path: Path | str, freeze: dict, allow_overwrite: bool = False) -> None:
    p = Path(path)
    if p.exists() and not allow_overwrite:
        raise FreezeError(f"refusing to overwrite existing freeze file: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(freeze), indent=2, ensure_ascii=False, sort_keys=True))
    os.replace(tmp, p)


def validate_method_freeze(
    freeze_or_path: dict | Path | str,
    *,
    expected_test_sha256: str | None = EXPECTED_TEST_SHA256,
    require_signoff: bool = True,
    allow_dry_run_signoff: bool = False,
    enforce_known_fingerprints: bool = True,
) -> dict:
    """Validate structure + all internal hashes of a method freeze.

    Returns a summary dict; raises :class:`FreezeError` on any violation.
    """
    if isinstance(freeze_or_path, (str, Path)):
        p = Path(freeze_or_path)
        if not p.exists():
            raise FreezeError(f"freeze file not found: {p}")
        try:
            freeze = json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            raise FreezeError(f"freeze file is not valid JSON: {exc}") from exc
    else:
        freeze = freeze_or_path
    if not isinstance(freeze, dict):
        raise FreezeError("freeze must be a JSON object")
    required = (
        "schema", "dataset", "created_utc", "method", "method_hash", "candidate",
        "strongest_classic_baseline", "data_fingerprints", "selection_count",
        "branches", "signoff",
    )
    missing = [k for k in required if k not in freeze]
    if missing:
        raise FreezeError(f"freeze missing required keys: {missing}")
    if freeze["schema"] != FREEZE_SCHEMA:
        raise FreezeError(f"freeze schema {freeze['schema']!r} != {FREEZE_SCHEMA!r}")
    if freeze["dataset"] != "curlie":
        raise FreezeError("freeze dataset must be 'curlie'")

    method = freeze["method"]
    if not isinstance(method, dict):
        raise FreezeError("freeze.method must be an object")
    recomputed_method = sha256_canonical(method)
    if freeze["method_hash"] != recomputed_method:
        raise FreezeError(
            f"method_hash mismatch: stored {freeze['method_hash']} != recomputed {recomputed_method}")

    cand = freeze["candidate"]
    if not isinstance(cand, dict):
        raise FreezeError("freeze.candidate must be an object")
    if "component_hash" not in cand:
        raise FreezeError("candidate missing component_hash")
    if cand["component_hash"] != compute_component_hash(cand):
        raise FreezeError("candidate component_hash mismatch")
    if "thresholds" not in cand or "thresholds_hash" not in cand:
        raise FreezeError("candidate must include frozen thresholds + thresholds_hash")
    th = np.asarray(cand["thresholds"], dtype=np.float64)
    if th.shape != (N_LABELS,):
        raise FreezeError(f"candidate thresholds must have shape ({N_LABELS},)")
    if cand["thresholds_hash"] != ev.threshold_vector_hash(th):
        raise FreezeError("candidate thresholds_hash mismatch")

    base = freeze["strongest_classic_baseline"]
    if not isinstance(base, dict) or not (base.get("id") or base.get("name")):
        raise FreezeError("strongest_classic_baseline needs id/name")
    if "thresholds" not in base or "thresholds_hash" not in base:
        raise FreezeError("strongest_classic_baseline needs thresholds + thresholds_hash")
    thb = np.asarray(base["thresholds"], dtype=np.float64)
    if thb.shape != (N_LABELS,):
        raise FreezeError(f"baseline thresholds must have shape ({N_LABELS},)")
    if base["thresholds_hash"] != ev.threshold_vector_hash(thb):
        raise FreezeError("baseline thresholds_hash mismatch")

    for name, item in (freeze.get("thresholds_registry") or {}).items():
        if "thresholds" not in item or "thresholds_hash" not in item:
            raise FreezeError(f"thresholds_registry[{name}] incomplete")
        thx = np.asarray(item["thresholds"], dtype=np.float64)
        if thx.shape != (N_LABELS,) or item["thresholds_hash"] != ev.threshold_vector_hash(thx):
            raise FreezeError(f"thresholds_registry[{name}] invalid")

    fps = freeze["data_fingerprints"]
    if not isinstance(fps, dict) or not all(s in fps for s in ("train", "validation", "test")):
        raise FreezeError("data_fingerprints must cover train/validation/test")
    for split in ("train", "validation"):
        got = fps[split].get("sha256_prefix16")
        if got is None or len(str(got)) != 16:
            raise FreezeError(f"data_fingerprints[{split}] needs sha256_prefix16")
        if enforce_known_fingerprints and got != EXPECTED_SHA256_PREFIX16[split]:
            raise FreezeError(
                f"data_fingerprints[{split}] prefix {got!r} != {EXPECTED_SHA256_PREFIX16[split]!r}")
    test_fp = fps["test"]
    stored_test_sha = test_fp.get("sha256") or test_fp.get("full_sha256")
    if not stored_test_sha or len(str(stored_test_sha)) != 64:
        raise FreezeError("data_fingerprints.test needs a full sha256")
    if test_fp.get("sha256_prefix16") != str(stored_test_sha)[:16]:
        raise FreezeError("data_fingerprints.test prefix does not match stored sha256")
    if enforce_known_fingerprints and test_fp.get("sha256_prefix16") != EXPECTED_SHA256_PREFIX16["test"]:
        raise FreezeError("data_fingerprints.test prefix mismatch")
    if expected_test_sha256 is not None and stored_test_sha != expected_test_sha256:
        raise FreezeError(
            f"data_fingerprints.test sha {stored_test_sha} != expected {expected_test_sha256}")

    if not isinstance(freeze["selection_count"], dict) or not freeze["selection_count"]:
        raise FreezeError("selection_count must be a non-empty object")
    if not isinstance(freeze["branches"], list):
        raise FreezeError("branches must be a list")

    signoff = freeze.get("signoff")
    if require_signoff:
        if not isinstance(signoff, dict):
            raise FreezeError("signoff missing (A5 sign-off required before test read)")
        signed_by = str(signoff.get("signed_by", "")).strip()
        signed_at = str(signoff.get("signed_at_utc", "")).strip()
        if not signed_by or not signed_at:
            raise FreezeError("signoff needs signed_by and signed_at_utc")
        if signed_by.upper().startswith("DRY_RUN") and not allow_dry_run_signoff:
            raise FreezeError("dry-run signoff is not accepted for a real confirmation read")

    return {
        "ok": True,
        "schema": FREEZE_SCHEMA,
        "method_hash": freeze["method_hash"],
        "candidate_component_hash": cand["component_hash"],
        "candidate_thresholds_hash": cand["thresholds_hash"],
        "baseline_id": base.get("id") or base.get("name"),
        "freeze_hash": sha256_canonical(freeze),
        "test_sha256": stored_test_sha,
        "signed_by": (signoff or {}).get("signed_by") if isinstance(signoff, dict) else None,
    }


def _frozen_thresholds_for(freeze: dict, model_id: str) -> tuple[np.ndarray, str]:
    """Look up frozen thresholds for a model name in the method freeze."""
    cand = freeze["candidate"]
    base = freeze["strongest_classic_baseline"]
    reg = freeze.get("thresholds_registry") or {}
    if model_id in reg:
        th = np.asarray(reg[model_id]["thresholds"], dtype=np.float64)
        return th, reg[model_id]["thresholds_hash"]
    if model_id == cand.get("name") or model_id == "candidate":
        return np.asarray(cand["thresholds"], dtype=np.float64), cand["thresholds_hash"]
    if model_id in (base.get("id"), base.get("name"), "strongest_classic_baseline"):
        return np.asarray(base["thresholds"], dtype=np.float64), base["thresholds_hash"]
    ref = freeze.get("reference_line_B_emb") or {}
    if model_id in (ref.get("id"), ref.get("name"), "B_emb") and "thresholds" in ref:
        th = np.asarray(ref["thresholds"], dtype=np.float64)
        return th, ref.get("thresholds_hash", ev.threshold_vector_hash(th))
    raise FreezeError(f"no frozen thresholds found for model {model_id!r}")


# --------------------------------------------------------------------------
# pristine test read gate (only path that reads test labels)
# --------------------------------------------------------------------------
def read_test_with_gate(
    freeze_path: Path | str = FREEZE_PATH,
    *,
    ledger_path: Path | str = LEDGER_PATH,
    test_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    budget: int = DEFAULT_TEST_BUDGET,
    evaluator: str = "confirmation",
    require_signoff: bool = True,
    allow_dry_run_signoff: bool = False,
    expected_test_sha256: str | None = EXPECTED_TEST_SHA256,
    enforce_known_fingerprints: bool = True,
) -> CurlieSplit:
    """Single gated entry point for reading Curlie test labels.

    Order (annex §9): validate freeze -> verify test fingerprint -> check
    ledger budget -> append ledger entry -> parse test labels.
    """
    freeze_summary = validate_method_freeze(
        freeze_path,
        expected_test_sha256=expected_test_sha256,
        require_signoff=require_signoff,
        allow_dry_run_signoff=allow_dry_run_signoff,
        enforce_known_fingerprints=enforce_known_fingerprints,
    )
    freeze = json.loads(Path(freeze_path).read_text())
    frozen_test_sha = freeze["data_fingerprints"]["test"].get("sha256") \
        or freeze["data_fingerprints"]["test"].get("full_sha256")
    path = Path(test_path) if test_path is not None else _curlie_path("test", data_dir)
    if not path.exists():
        raise FileNotFoundError(f"missing Curlie test file: {path}")
    test_sha = sha256_file(path)
    if test_sha != frozen_test_sha:
        raise FingerprintError(
            f"test file sha256 {test_sha} != frozen {frozen_test_sha}")
    if expected_test_sha256 is not None and test_sha != expected_test_sha256:
        raise FingerprintError(
            f"test file sha256 {test_sha} != annex locked {expected_test_sha256}")
    existing = ledger_count(ledger_path, dataset="curlie")
    if existing >= int(budget):
        raise TestAccessError(
            f"Curlie test read budget exhausted: {existing}/{budget} ledger entries "
            f"in {ledger_path}")
    entry = {
        "schema": LEDGER_SCHEMA,
        "timestamp_utc": now_utc(),
        "type": "test_read",
        "dataset": "curlie",
        "read_index": existing + 1,
        "budget": int(budget),
        "method_hash": freeze_summary["method_hash"],
        "candidate_hash": freeze_summary["candidate_component_hash"],
        "candidate_thresholds_hash": freeze_summary["candidate_thresholds_hash"],
        "baseline_id": freeze_summary["baseline_id"],
        "freeze_hash": freeze_summary["freeze_hash"],
        "freeze_path": str(Path(freeze_path)),
        "test_sha256": test_sha,
        "evaluator": evaluator,
        "harness_version": HARNESS_VERSION,
    }
    # ledger first, then parse labels
    append_ledger_entry(ledger_path, entry)
    df = pd.read_parquet(path, columns=["domain", "labels"])
    domains = df["domain"].astype(str).map(normalize_domain).to_numpy()
    y, y_single = labels_to_matrix(df["labels"])
    return CurlieSplit(
        name="test", domains=domains, y=y, y_single=y_single,
        sha256=test_sha, sha256_prefix16=test_sha[:16], ledger_entry=entry,
    )


# --------------------------------------------------------------------------
# checkpointed confirmation executor (resume never re-reads test)
# --------------------------------------------------------------------------
def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def confirmation_execute(
    freeze_path: Path | str,
    model_scorers: dict[str, Callable[[np.ndarray], np.ndarray]],
    *,
    out_path: Path | str,
    checkpoint_dir: Path | str,
    ledger_path: Path | str = LEDGER_PATH,
    test_path: Path | str | None = None,
    data_dir: Path | str | None = None,
    budget: int = DEFAULT_TEST_BUDGET,
    evaluator: str = "confirmation",
    require_signoff: bool = True,
    allow_dry_run_signoff: bool = False,
    expected_test_sha256: str | None = EXPECTED_TEST_SHA256,
    enforce_known_fingerprints: bool = True,
    bootstrap_B: int = 5000,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    reference: str | None = None,
    compute_model_ci: bool = True,
    metrics_for_ci: list[str] | None = None,
    comparison_metrics: list[str] | None = None,
) -> dict:
    """Execute (or resume) a frozen confirmation evaluation on test.

    First run: freeze validation -> test fingerprint -> ledger append ->
    read test once -> save test arrays + scores per model in ``checkpoint_dir``
    -> metrics/comparisons -> out JSON.
    Resume (manifest present): loads arrays/scores from checkpoint and **does
    not** call the gate or the ledger again (crash-safe; no second test read).
    """
    ck = Path(checkpoint_dir)
    manifest_path = ck / "manifest.json"
    freeze_summary = validate_method_freeze(
        freeze_path,
        expected_test_sha256=expected_test_sha256,
        require_signoff=require_signoff,
        allow_dry_run_signoff=allow_dry_run_signoff,
        enforce_known_fingerprints=enforce_known_fingerprints,
    )
    freeze = json.loads(Path(freeze_path).read_text())

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("freeze_hash") != freeze_summary["freeze_hash"]:
            raise FreezeError("checkpoint manifest freeze_hash differs from current freeze")
        if manifest.get("method_hash") != freeze_summary["method_hash"]:
            raise FreezeError("checkpoint manifest method_hash differs from current freeze")
        y = np.load(ck / "test_y.npy")
        y_single = np.load(ck / "test_y_single.npy")
        domains = np.load(ck / "test_domains.npy", allow_pickle=True)
        test_sha = manifest["test_sha256"]
        expected_sha = freeze["data_fingerprints"]["test"].get("sha256") \
            or freeze["data_fingerprints"]["test"].get("full_sha256")
        if test_sha != expected_sha:
            raise FingerprintError("checkpoint test_sha256 differs from frozen hash")
        resumed_read = True
        ledger_entry = manifest.get("ledger_entry")
    else:
        # No manifest: only path is the gated read.  If the ledger already has
        # an entry (crash between ledger append and manifest write), the gate
        # below refuses a second read (budget exhausted) rather than silently
        # consuming another read.
        split = read_test_with_gate(
            freeze_path, ledger_path=ledger_path, test_path=test_path,
            data_dir=data_dir, budget=budget, evaluator=evaluator,
            require_signoff=require_signoff,
            allow_dry_run_signoff=allow_dry_run_signoff,
            expected_test_sha256=expected_test_sha256,
            enforce_known_fingerprints=enforce_known_fingerprints,
        )
        y, y_single, domains = split.y, split.y_single, split.domains
        test_sha = split.sha256
        ledger_entry = split.ledger_entry
        ck.mkdir(parents=True, exist_ok=True)
        _atomic_save_npy(ck / "test_y.npy", y)
        _atomic_save_npy(ck / "test_y_single.npy", y_single)
        _atomic_save_npy(ck / "test_domains.npy", domains)
        manifest = {
            "schema": CONFIRM_SCHEMA,
            "created_utc": now_utc(),
            "freeze_hash": freeze_summary["freeze_hash"],
            "method_hash": freeze_summary["method_hash"],
            "candidate_hash": freeze_summary["candidate_component_hash"],
            "test_sha256": test_sha,
            "n": int(y.shape[0]),
            "ledger_entry": ledger_entry,
            "harness_version": HARNESS_VERSION,
        }
        _atomic_write_json(manifest_path, manifest)
        resumed_read = False

    models_res: dict[str, Any] = {}
    resumed_models: list[str] = []
    for name, scorer in model_scorers.items():
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        prob_path = ck / f"prob_{safe}.npy"
        meta_path = ck / f"model_{safe}.json"
        thresholds, th_hash = _frozen_thresholds_for(freeze, name)
        if prob_path.exists() and meta_path.exists():
            saved = json.loads(meta_path.read_text())
            if saved.get("thresholds_hash") == th_hash and saved.get("n") == int(y.shape[0]):
                models_res[name] = saved
                resumed_models.append(name)
                continue
        if prob_path.exists():
            prob = np.load(prob_path)
        else:
            prob = np.asarray(scorer(domains), dtype=np.float64)
            if prob.shape != y.shape:
                raise ValueError(f"scorer {name!r} returned shape {prob.shape}, expected {y.shape}")
            if not np.isfinite(prob).all():
                raise ValueError(f"scorer {name!r} returned non-finite probabilities")
            _atomic_save_npy(prob_path, prob)
        point = ev.evaluate_multilabel(
            y, prob, thresholds=thresholds, labels=LABEL_NAMES, y_single=y_single)
        rec: dict[str, Any] = {
            "thresholds": [float(x) for x in thresholds],
            "thresholds_hash": th_hash,
            "n": int(y.shape[0]),
            "point": point,
        }
        if compute_model_ci:
            ci = ev.single_ci_multilabel(
                y, prob, thresholds=thresholds, labels=LABEL_NAMES,
                y_single=y_single, metrics=metrics_for_ci, B=bootstrap_B,
                seed=bootstrap_seed,
            )
            rec["ci"] = {"ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "n_valid": ci["n_valid"], "B": ci["B"],
                         "per_class_f1_ci_low": ci["per_class_f1_ci_low"],
                         "per_class_f1_ci_high": ci["per_class_f1_ci_high"]}
        models_res[name] = rec
        _atomic_write_json(meta_path, rec)

    comparisons: dict[str, Any] = {}
    if reference is not None:
        if reference not in model_scorers:
            raise ValueError(f"reference model {reference!r} not in model_scorers")
        th_ref, _ = _frozen_thresholds_for(freeze, reference)
        prob_ref = np.load(ck / f"prob_{re.sub(r'[^A-Za-z0-9_.-]', '_', reference)}.npy")
        for name in model_scorers:
            if name == reference:
                continue
            th_a, _ = _frozen_thresholds_for(freeze, name)
            prob_a = np.load(ck / f"prob_{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.npy")
            comparisons[f"{name}-{reference}"] = ev.paired_delta_multilabel(
                y, prob_a, prob_ref, thresholds_a=th_a, thresholds_b=th_ref,
                metrics=comparison_metrics, labels=LABEL_NAMES, y_single=y_single,
                B=bootstrap_B, seed=bootstrap_seed,
            )

    result = {
        "schema": CONFIRM_SCHEMA,
        "generated_utc": now_utc(),
        "harness_version": HARNESS_VERSION,
        "metrics_version": ev.METRICS_VERSION_GENERIC,
        "freeze_summary": freeze_summary,
        "dataset": "curlie",
        "n": int(y.shape[0]),
        "test_read": {
            "test_sha256": test_sha,
            "resumed_from_checkpoint": resumed_read,
            "ledger_entry": ledger_entry,
        },
        "config": {
            "bootstrap_B": int(bootstrap_B),
            "bootstrap_seed": int(bootstrap_seed),
            "reference": reference,
            "compute_model_ci": bool(compute_model_ci),
            "metrics_for_ci": metrics_for_ci,
            "comparison_metrics": comparison_metrics,
        },
        "models": models_res,
        "comparisons": comparisons,
        "checkpoint": {
            "dir": str(ck),
            "resumed_models": resumed_models,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
    }
    _atomic_write_json(Path(out_path), result)
    return result


# --------------------------------------------------------------------------
# baseline family (annex §4)
# --------------------------------------------------------------------------
BASELINE_CONFIG_FULL = {
    "min_df": 3,
    "char_ngram": (2, 5),
    "word_ngram": (1, 2),
    "char_max_features": 50000,
    "word_max_features": 50000,
    "C_grid": [0.1, 1.0, 10.0],
    "lr_max_iter": 300,
    "tfidf_xgb_max_features": 20000,
    "xgb_grid": [
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05},
        {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05},
    ],
    "svd_components": 128,
    "emb_char_max_features": 20000,
    "n_jobs": 8,
}

BASELINE_CONFIG_DRYRUN = {
    "min_df": 2,
    "char_ngram": (2, 5),
    "word_ngram": (1, 2),
    "char_max_features": 4000,
    "word_max_features": 4000,
    "C_grid": [1.0],
    "lr_max_iter": 200,
    "tfidf_xgb_max_features": 3000,
    "xgb_grid": [{"n_estimators": 15, "max_depth": 4, "learning_rate": 0.1}],
    "svd_components": 16,
    "emb_char_max_features": 3000,
    "n_jobs": 4,
}


def _try_c2_module():
    """Import C2's curlie_baselines module if present (collaboration seam)."""
    try:
        from experiments.campaign2 import curlie_baselines as c2b
        if all(hasattr(c2b, fn) for fn in ("structured_frame", "fit_ovr_lr", "fit_xgb_multilabel")):
            return c2b
    except Exception:  # noqa: BLE001
        return None
    return None


def _make_lr(C: float = 1.0, max_iter: int = 300, seed: int = SEED) -> LogisticRegression:
    sig = inspect.signature(LogisticRegression).parameters
    kw = {"alpha": 1.0 / float(C)} if "alpha" in sig else {"C": float(C)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return LogisticRegression(solver="liblinear", max_iter=int(max_iter),
                                  random_state=seed, **kw)


def _ovr_fit_predict(
    Xtr, ytr, Xva, make_clf: Callable[[], Any], n_classes: int = N_LABELS,
) -> tuple[np.ndarray, list[Any]]:
    """Per-class binary OvR wrapper; degenerate training class -> prior."""
    n_val = Xva.shape[0]
    probs = np.zeros((n_val, n_classes), dtype=np.float64)
    models: list[Any] = []
    for j in range(n_classes):
        yj = np.asarray(ytr[:, j]).astype(int)
        if np.unique(yj).size < 2:
            probs[:, j] = float(yj.mean()) if yj.size else 0.0
            models.append(None)
            continue
        clf = make_clf()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            clf.fit(Xtr, yj)
        probs[:, j] = clf.predict_proba(Xva)[:, 1]
        models.append(clf)
    return probs, models


def _fit_lr_ovr(
    Xtr, ytr, Xva, C: float, max_iter: int, seed: int = SEED,
    c2=None,
) -> tuple[np.ndarray, str]:
    """Fit 14-class OvR LR; delegate to C2 helper when available."""
    if c2 is not None and all(np.unique(ytr[:, j]).size == 2 for j in range(ytr.shape[1])):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                clf = c2.fit_ovr_lr(Xtr, ytr, C=C, max_iter=max_iter)
                prob = np.asarray(clf.predict_proba(Xva), dtype=np.float64)
            if prob.shape == (Xva.shape[0], ytr.shape[1]):
                return prob, "c2.curlie_baselines.fit_ovr_lr"
        except Exception:  # noqa: BLE001
            pass
    prob, _ = _ovr_fit_predict(Xtr, ytr, Xva, lambda: _make_lr(C, max_iter, seed))
    return prob, "fallback.ovr_binary_lr"


def _tfidf_matrices(
    train_domains, val_domains, analyzer: str, config: dict, max_features: int | None = None,
) -> tuple[Any, Any]:
    min_df = int(config.get("min_df", 3))
    if analyzer == "char":
        vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=tuple(config.get("char_ngram", (2, 5))),
            max_features=int(max_features or config.get("char_max_features", 50000)),
            min_df=min_df, sublinear_tf=True,
        )
    elif analyzer == "word":
        vec = TfidfVectorizer(
            analyzer="word", token_pattern=r"[a-z0-9]+",
            ngram_range=tuple(config.get("word_ngram", (1, 2))),
            max_features=int(max_features or config.get("word_max_features", 50000)),
            min_df=min_df, sublinear_tf=True,
        )
    else:
        raise ValueError(f"unknown analyzer {analyzer!r}")
    Xtr = vec.fit_transform(train_domains)
    Xva = vec.transform(val_domains)
    return Xtr, Xva


def _get_text_cache(train_domains, val_domains, config, cache, key, analyzer, max_features=None):
    if cache is not None and key in cache:
        return cache[key]
    Xtr, Xva = _tfidf_matrices(train_domains, val_domains, analyzer, config,
                               max_features=max_features)
    if cache is not None:
        cache[key] = (Xtr, Xva)
    return Xtr, Xva


def _structured_features_fallback(domains_train, domains_val):
    """Minimal structural domain features fallback (used if C2 module absent)."""
    def tld(s):
        s = str(s).strip().lower().rstrip(".")
        return s.rsplit(".", 1)[-1] if "." in s else "<none>"
    tld_tr = [tld(x) for x in domains_train]
    tld_va = [tld(x) for x in domains_val]
    freq = pd.Series(tld_tr).value_counts()
    top = list(freq.head(60).index)
    logfreq = {k: float(np.log1p(v)) for k, v in freq.items()}
    idx = {t: j for j, t in enumerate(top)}

    def build(doms, tlds):
        s = pd.Series([str(x).strip().lower() for x in doms])
        n_len = s.str.len().to_numpy(dtype=np.float32)
        n_dots = s.str.count(r"\.").to_numpy(dtype=np.float32)
        n_digit = s.str.count(r"\d").to_numpy(dtype=np.float32)
        n_hyphen = s.str.count("-").to_numpy(dtype=np.float32)
        n_letter = s.str.count(r"[a-z]").to_numpy(dtype=np.float32)
        n_vowel = s.str.count(r"[aeiou]").to_numpy(dtype=np.float32)
        n_tok = s.str.count(r"[a-z0-9]+").to_numpy(dtype=np.float32)
        segs = s.str.split(".").to_list()
        first_len = np.array([len(x[0]) if x else 0 for x in segs], dtype=np.float32)
        last_len = np.array([len(x[-1]) if x else 0 for x in segs], dtype=np.float32)
        base = np.column_stack([
            n_len, n_dots, n_dots + 1, n_digit, n_digit / np.maximum(n_len, 1),
            n_hyphen, n_letter, n_letter / np.maximum(n_len, 1), n_vowel,
            n_vowel / np.maximum(n_len, 1), n_tok, first_len, last_len,
            np.array([logfreq.get(t, 0.0) for t in tlds], dtype=np.float32),
            np.array([len(t) for t in tlds], dtype=np.float32),
            np.array([t.startswith("xn--") for t in tlds], dtype=np.float32),
        ]).astype(np.float32)
        oh = np.zeros((len(doms), len(top)), dtype=np.float32)
        for i, t in enumerate(tlds):
            j = idx.get(t)
            if j is not None:
                oh[i, j] = 1.0
        return np.hstack([base, oh])
    return build(domains_train, tld_tr), build(domains_val, tld_va)


def _xgb_ovr_fit_predict(Xtr, ytr, Xva, *, n_estimators=200, max_depth=4,
                         learning_rate=0.1, seed=SEED, n_jobs=8):
    params = dict(
        n_estimators=int(n_estimators), max_depth=int(max_depth),
        learning_rate=float(learning_rate), subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, reg_lambda=1.0, tree_method="hist",
        n_jobs=int(n_jobs), random_state=int(seed), eval_metric="logloss",
    )
    probs, _ = _ovr_fit_predict(
        Xtr, ytr, Xva, lambda: xgb.XGBClassifier(**params))
    return probs


def _macro_f1_at(y_true, prob, thresholds):
    pred = prob >= thresholds[None, :]
    yb = y_true.astype(bool)
    tp = np.count_nonzero(pred & yb, axis=0).astype(np.float64)
    fp = np.count_nonzero(pred & ~yb, axis=0).astype(np.float64)
    fn = np.count_nonzero(~pred & yb, axis=0).astype(np.float64)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())


def _val_macro_f1(y_true, prob):
    th = ev.select_thresholds_multilabel(y_true, prob)
    return _macro_f1_at(y_true, prob, th), th


def _baseline_options(model_id: str, config: dict) -> list[dict]:
    if model_id in ("B_char", "B_word", "B_charword", "B_emb"):
        return [{"C": float(c)} for c in config.get("C_grid", [1.0])]
    if model_id in ("B_tfidf_xgb", "B_struct"):
        grid = config.get("xgb_grid") or [{"n_estimators": 100, "max_depth": 4,
                                           "learning_rate": 0.1}]
        return [dict(g) for g in grid]
    return [{}]


def fit_baseline_predict(
    model_id: str,
    train_domains: np.ndarray,
    y_train: np.ndarray,
    eval_domains: np.ndarray,
    config: dict | None = None,
    options: dict | None = None,
    cache: dict | None = None,
    seed: int = SEED,
    c2=None,
) -> tuple[np.ndarray, dict]:
    """Fit one baseline on train domains -> (n_eval,14) probabilities + meta.

    C2's ``curlie_baselines`` helpers are delegated to when importable
    (structured features + OvR LR); a compact fallback keeps the harness
    runnable without the untracked C2 module.
    """
    cfg = {**BASELINE_CONFIG_FULL, **(config or {})}
    opts = dict(options or {})
    model_id = str(model_id)
    if model_id not in BASELINE_IDS:
        raise ValueError(f"unknown baseline {model_id!r}; choose from {list(BASELINE_IDS)}")
    if c2 is None:
        c2 = _try_c2_module()
    n = len(eval_domains)
    meta: dict[str, Any] = {"id": model_id, "options": opts}

    if model_id == "B_maj":
        priors = np.asarray(y_train.mean(axis=0), dtype=np.float64)
        prob = np.tile(priors, (n, 1))
        meta.update(note="per-class train prior probabilities; same threshold policy")
        return prob, meta

    if model_id in ("B_char", "B_word", "B_charword"):
        key = ("text", model_id, cfg["min_df"], cfg["char_max_features"],
               cfg["word_max_features"])
        if cache is not None and key in cache:
            Xtr, Xva = cache[key]
            vmeta = cache.get(("text_meta", key), {})
        else:
            if model_id == "B_char":
                Xtr, Xva = _tfidf_matrices(train_domains, eval_domains, "char", cfg)
                vmeta = {"analyzer": "char_wb", "ngram_range": list(cfg["char_ngram"]),
                         "max_features": cfg["char_max_features"]}
            elif model_id == "B_word":
                Xtr, Xva = _tfidf_matrices(train_domains, eval_domains, "word", cfg)
                vmeta = {"analyzer": "word", "ngram_range": list(cfg["word_ngram"]),
                         "max_features": cfg["word_max_features"]}
            else:
                Xc_tr, Xc_va = _get_text_cache(
                    train_domains, eval_domains, cfg, cache,
                    ("text", "B_char", cfg["min_df"], cfg["char_max_features"],
                     cfg["word_max_features"]), "char")
                Xw_tr, Xw_va = _get_text_cache(
                    train_domains, eval_domains, cfg, cache,
                    ("text", "B_word", cfg["min_df"], cfg["char_max_features"],
                     cfg["word_max_features"]), "word")
                Xtr = sp.hstack([Xc_tr, Xw_tr], format="csr")
                Xva = sp.hstack([Xc_va, Xw_va], format="csr")
                vmeta = {"analyzer": "char_wb+word union",
                         "char_max_features": cfg["char_max_features"],
                         "word_max_features": cfg["word_max_features"]}
            if cache is not None:
                cache[key] = (Xtr, Xva)
                cache[("text_meta", key)] = vmeta
        C = float(opts.get("C", 1.0))
        prob, backend = _fit_lr_ovr(Xtr, y_train, Xva, C=C,
                                    max_iter=int(cfg["lr_max_iter"]), seed=seed, c2=c2)
        meta.update(vectorizer=vmeta, C=C, lr_backend=backend,
                    note="14-class OvR logistic regression (liblinear)")
        return prob, meta

    if model_id == "B_tfidf_xgb":
        key = ("text", "xgb", cfg["min_df"], cfg["tfidf_xgb_max_features"])
        Xtr, Xva = _get_text_cache(
            train_domains, eval_domains, cfg, cache, key, "char",
            max_features=cfg["tfidf_xgb_max_features"])
        prob = _xgb_ovr_fit_predict(
            Xtr, y_train, Xva,
            n_estimators=opts.get("n_estimators", 200),
            max_depth=opts.get("max_depth", 4),
            learning_rate=opts.get("learning_rate", 0.1),
            seed=seed, n_jobs=cfg.get("n_jobs", 8))
        meta.update(
            vectorizer={"analyzer": "char_wb", "max_features": cfg["tfidf_xgb_max_features"],
                        "selection": "top-k by term frequency inside train fold"},
            xgb={k: opts.get(k) for k in ("n_estimators", "max_depth", "learning_rate")},
            note="TF-IDF top-k + XGB OvR (14 independent binary models)",
        )
        return prob, meta

    if model_id == "B_struct":
        key = ("struct",)
        if cache is not None and key in cache:
            Xtr, Xva, smeta = cache[key]
        else:
            if c2 is not None:
                try:
                    Xtr, Xva = c2.structured_frame(train_domains, eval_domains)
                    Xtr = np.asarray(Xtr, dtype=np.float32)
                    Xva = np.asarray(Xva, dtype=np.float32)
                    smeta = {"backend": "c2.curlie_baselines.structured_frame"}
                except Exception:  # noqa: BLE001
                    Xtr, Xva = _structured_features_fallback(train_domains, eval_domains)
                    smeta = {"backend": "fallback.struct_features"}
                    c2 = None
            else:
                Xtr, Xva = _structured_features_fallback(train_domains, eval_domains)
                smeta = {"backend": "fallback.struct_features"}
            smeta["n_features"] = int(Xtr.shape[1])
            if cache is not None:
                cache[key] = (Xtr, Xva, smeta)
        prob = _xgb_ovr_fit_predict(
            Xtr, y_train, Xva,
            n_estimators=opts.get("n_estimators", 200),
            max_depth=opts.get("max_depth", 4),
            learning_rate=opts.get("learning_rate", 0.1),
            seed=seed, n_jobs=cfg.get("n_jobs", 8))
        meta.update(struct_features=smeta,
                    xgb={k: opts.get(k) for k in ("n_estimators", "max_depth", "learning_rate")},
                    note="structural domain features + XGB OvR")
        return prob, meta

    if model_id == "B_emb":
        key = ("emb_features", cfg["min_df"], cfg["svd_components"],
               cfg["emb_char_max_features"])
        if cache is not None and key in cache:
            Ztr, Zva, emeta = cache[key]
        else:
            Xtr, Xva = _get_text_cache(
                train_domains, eval_domains, cfg, cache,
                ("text", "emb", cfg["min_df"], cfg["emb_char_max_features"]),
                "char", max_features=cfg["emb_char_max_features"])
            svd = TruncatedSVD(n_components=int(cfg["svd_components"]),
                               random_state=seed, n_iter=3)
            Ztr = svd.fit_transform(Xtr).astype(np.float64)
            Zva = svd.transform(Xva).astype(np.float64)
            scaler = StandardScaler().fit(Ztr)
            Ztr = scaler.transform(Ztr).astype(np.float64)
            Zva = scaler.transform(Zva).astype(np.float64)
            emeta = {
                "approx": True,
                "method": "char_wb TF-IDF(2-5) -> TruncatedSVD -> StandardScaler -> OvR LR",
                "svd_components": int(cfg["svd_components"]),
                "svd_explained_variance": float(svd.explained_variance_ratio_.sum()),
                "note": "APPROXIMATE frozen-embedding reference line; NOT a "
                        "pretrained encoder (sentence-transformers not installed). "
                        "Replace with a frozen encoder + LR when available.",
            }
            if cache is not None:
                cache[key] = (Ztr, Zva, emeta)
        C = float(opts.get("C", 1.0))
        prob, backend = _fit_lr_ovr(Ztr, y_train, Zva, C=C,
                                    max_iter=int(cfg["lr_max_iter"]), seed=seed, c2=None)
        meta.update(emb=emeta, C=C, lr_backend=backend)
        return prob, meta

    raise AssertionError("unreachable")


def run_baseline_family(
    train: CurlieSplit,
    val: CurlieSplit,
    *,
    model_ids: list[str] | None = None,
    config: dict | None = None,
    seed: int = SEED,
    bootstrap_B: int | None = None,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    return_probs: bool = True,
    selection_counter: SelectionCounter | None = None,
) -> dict:
    """Run annex §4 baseline family on train -> validation (never test)."""
    if train.y is None or val.y is None:
        raise TestAccessError("baseline runner requires labelled train/validation splits")
    cfg = {**BASELINE_CONFIG_FULL, **(config or {})}
    model_ids = list(model_ids or BASELINE_IDS)
    c2 = _try_c2_module()
    cache: dict = {}
    models: dict[str, Any] = {}
    probs: dict[str, np.ndarray] = {}
    t_all = time.time()
    for mid in model_ids:
        options_list = _baseline_options(mid, cfg)
        t0 = time.time()
        best = None
        grid_results = []
        for opts in options_list:
            prob, meta = fit_baseline_predict(
                mid, train.domains, train.y, val.domains, config=cfg,
                options=opts, cache=cache, seed=seed, c2=c2)
            mf1, th = _val_macro_f1(val.y, prob)
            grid_results.append({"options": opts, "val_macro_f1": float(mf1)})
            if best is None or mf1 > best["val_macro_f1"] + 1e-12:
                best = {"options": opts, "val_macro_f1": float(mf1), "prob": prob,
                        "thresholds": th, "meta": meta}
        prob = best["prob"]
        thresholds = best["thresholds"]
        point = ev.evaluate_multilabel(
            val.y, prob, thresholds=thresholds, labels=LABEL_NAMES,
            y_single=val.y_single,
        )
        rec: dict[str, Any] = {
            "id": mid,
            "thresholds": [float(x) for x in thresholds],
            "thresholds_hash": ev.threshold_vector_hash(thresholds),
            "point": point,
            "selected_options": best["options"],
            "grid_results": grid_results,
            "meta": best["meta"],
            "fit_predict_s": round(time.time() - t0, 2),
        }
        if bootstrap_B is not None:
            ci = ev.single_ci_multilabel(
                val.y, prob, thresholds=thresholds, labels=LABEL_NAMES,
                y_single=val.y_single, B=int(bootstrap_B), seed=bootstrap_seed)
            rec["ci"] = {"ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                         "B": ci["B"], "n_valid": ci["n_valid"]}
        models[mid] = rec
        probs[mid] = prob
        if selection_counter is not None:
            selection_counter.record("baseline_models_fit", 1, {"id": mid})
            selection_counter.record("baseline_configs_fit", len(options_list), {"id": mid})

    classic = [m for m in model_ids if m in CLASSIC_BASELINE_IDS]
    if classic:
        def _rank(m):
            return (models[m]["point"]["metrics"]["macro_f1"],
                    -SIMPLICITY_ORDER.get(m, 99))
        strongest = max(classic, key=_rank)
        sr = models[strongest]
        strongest_block = {
            "id": strongest,
            "selection_metric": "val macro-F1 @ per-class val-tuned thresholds (annex §4)",
            "thresholds": sr["thresholds"],
            "thresholds_hash": sr["thresholds_hash"],
            "selected_options": sr["selected_options"],
            **{k: sr["point"]["metrics"][k] for k in
               ("macro_f1", "micro_f1", "mAP", "macro_auc", "exact_match",
                "hamming_accuracy")},
            "per_class_f1": sr["point"]["per_class_f1"],
        }
    else:
        strongest_block = None

    out = {
        "models": models,
        "strongest_classic_baseline": strongest_block,
        "baseline_ids": model_ids,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        "c2_module_available": c2 is not None,
        "runtime_s": round(time.time() - t_all, 2),
    }
    if return_probs:
        out["prob_arrays"] = probs
    return out


def load_c2_baseline_report(path: Path | str = C2_BASELINES_JSON) -> dict | None:
    """Adopt C2's published ``curlie_baselines.json`` if it exists (no refit)."""
    p = Path(path)
    if not p.exists():
        return None
    raw = json.loads(p.read_text())
    name_map = {
        "B_maj": "B_maj",
        "B_char_lr": "B_char",
        "B_word_lr": "B_word",
        "B_charword_lr": "B_charword",
        "B_tfidf_svd128_xgb": "B_tfidf_xgb",
        "B_struct_xgb": "B_struct",
        "B_char_sgd": "B_char_sgd",
    }
    adopted: dict[str, Any] = {}
    for c2_name, rec in (raw.get("models") or {}).items():
        mapped = name_map.get(c2_name, c2_name)
        adopted[mapped] = {
            "source_name": c2_name,
            "macro_f1": rec.get("macro_f1"),
            "micro_f1": rec.get("micro_f1"),
            "mAP": rec.get("mAP"),
            "macro_auc": rec.get("macro_auc"),
            "exact_match": rec.get("exact_match"),
            "hamming_accuracy": rec.get("hamming_accuracy"),
            "thresholds": rec.get("thresholds"),
            "thresholds_hash": (ev.threshold_vector_hash(rec["thresholds"])
                                if rec.get("thresholds") is not None else None),
            "n": rec.get("n"),
            "C": rec.get("C"),
            "note": "adopted from C2 curlie_baselines.json (no refit)",
        }
    return {
        "path": str(p),
        "generated_utc": raw.get("generated_utc"),
        "strongest_classic_baseline": raw.get("strongest_classic_baseline"),
        "models": adopted,
        "test_labels_read": (raw.get("data") or {}).get("test_labels_read"),
    }


# --------------------------------------------------------------------------
# residual stage (base_margin = fold-local logit(base_oof), <=60 semantic cols)
# --------------------------------------------------------------------------
def prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def logit_to_prob(z: np.ndarray) -> np.ndarray:
    return expit(np.asarray(z, dtype=np.float64))


RESIDUAL_DEFAULTS = {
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
    "monotone_constraints": {},
    "seed": SEED,
}
RESIDUAL_DRYRUN = {
    "n_estimators": 15,
    "max_depth": 3,
    "learning_rate": 0.1,
    "min_child_weight": 1.0,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "n_jobs": 4,
}


def _interaction_features(semantic: pd.DataFrame, pairs) -> list[np.ndarray]:
    out = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"interaction pair must be [a, b], got {pair!r}")
        a, b = str(pair[0]), str(pair[1])
        if a not in semantic.columns or b not in semantic.columns:
            raise ValueError(f"interaction pair columns {pair!r} not in semantic frame")
        out.append(semantic[a].to_numpy(dtype=np.float64)
                   * semantic[b].to_numpy(dtype=np.float64))
    return out


class ResidualStage:
    """XGB residual stage: base_margin = logit(base_oof); semantic cols only."""

    def __init__(self, config: dict | None = None):
        self.config = {**RESIDUAL_DEFAULTS, **(config or {})}
        self.max_semantic_cols = int(self.config["max_semantic_cols"])
        self.max_interaction_cols = int(self.config["max_interaction_cols"])
        if self.max_semantic_cols > 60:
            raise BudgetError("semantic column budget exceeds 60 (annex §5)")
        self.semantic_cols_: list[str] = []
        self.interaction_pairs_: list[tuple[str, str]] = [
            (str(a), str(b)) for a, b in self.config.get("interaction_pairs", [])
        ]
        self.feature_names_: list[str] = []
        self.models_: list[Any] = []
        self.monotone_: dict[str, int] = {
            str(k): int(v) for k, v in (self.config.get("monotone_constraints") or {}).items()
        }
        self.fitted_ = False

    def config_hash(self) -> str:
        return sha256_canonical(self.config)

    def _design(self, semantic: pd.DataFrame) -> np.ndarray:
        if not isinstance(semantic, pd.DataFrame):
            raise TypeError("semantic features must be a pandas.DataFrame")
        if self.fitted_ and list(semantic.columns) != self.semantic_cols_:
            raise ValueError("semantic columns do not match fitted columns")
        if len(semantic.columns) > self.max_semantic_cols:
            raise BudgetError(
                f"semantic block has {len(semantic.columns)} columns > budget "
                f"{self.max_semantic_cols}")
        if len(self.interaction_pairs_) > self.max_interaction_cols:
            raise BudgetError("interaction column budget exceeded")
        base = semantic.to_numpy(dtype=np.float64)
        inter = _interaction_features(semantic, self.interaction_pairs_)
        X = np.column_stack([base, *inter]) if inter else base
        if X.shape[1] > self.max_semantic_cols + self.max_interaction_cols:
            raise BudgetError("total residual feature budget exceeded")
        return X

    def fit(
        self, semantic: pd.DataFrame, y: np.ndarray, base_oof_logits: np.ndarray,
    ) -> "ResidualStage":
        if not isinstance(semantic, pd.DataFrame):
            raise TypeError("semantic features must be a pandas.DataFrame")
        y = np.asarray(y)
        if y.ndim != 2:
            raise ValueError("y must be (n, C)")
        base = np.asarray(base_oof_logits, dtype=np.float64)
        if base.shape != y.shape:
            raise ValueError(f"base_oof_logits must have shape {y.shape}, got {base.shape}")
        if semantic.shape[0] != y.shape[0]:
            raise ValueError("semantic rows must align with y")
        if not np.isfinite(base).all():
            raise ValueError("base_oof_logits must be finite (fold-local logit(base_oof))")
        self.semantic_cols_ = list(semantic.columns)
        self.feature_names_ = list(self.semantic_cols_) + [
            f"inter::{a}*{b}" for a, b in self.interaction_pairs_]
        X = self._design(semantic)
        C = y.shape[1]
        monotone = [self.monotone_.get(c, 0) for c in self.feature_names_]
        self.models_ = []
        for j in range(C):
            yj = np.asarray(y[:, j]).astype(int)
            params = {
                "n_estimators": int(self.config["n_estimators"]),
                "max_depth": int(self.config["max_depth"]),
                "learning_rate": float(self.config["learning_rate"]),
                "subsample": float(self.config["subsample"]),
                "colsample_bytree": float(self.config["colsample_bytree"]),
                "min_child_weight": float(self.config["min_child_weight"]),
                "reg_lambda": float(self.config["reg_lambda"]),
                "tree_method": str(self.config["tree_method"]),
                "n_jobs": int(self.config["n_jobs"]),
                "random_state": int(self.config["seed"]),
                "eval_metric": "logloss",
            }
            if any(monotone):
                params["monotone_constraints"] = tuple(monotone)
            model = xgb.XGBClassifier(**params)
            model.fit(X, yj, base_margin=base[:, j])
            self.models_.append(model)
        self.fitted_ = True
        return self

    def predict_components(
        self, semantic: pd.DataFrame, base_logits: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.fitted_:
            raise RuntimeError("ResidualStage is not fitted")
        X = self._design(semantic)
        base = np.asarray(base_logits, dtype=np.float64)
        n = X.shape[0]
        C = len(self.models_)
        if base.shape != (n, C):
            raise ValueError(f"base_logits must have shape {(n, C)}, got {base.shape}")
        if not np.isfinite(base).all():
            raise ValueError("base_logits must be finite")
        final_logit = np.zeros((n, C), dtype=np.float64)
        for j, model in enumerate(self.models_):
            final_logit[:, j] = np.asarray(
                model.predict(X, output_margin=True, base_margin=base[:, j]),
                dtype=np.float64,
            )
        return final_logit, logit_to_prob(final_logit)

    def predict_proba(self, semantic: pd.DataFrame, base_logits: np.ndarray) -> np.ndarray:
        _, prob = self.predict_components(semantic, base_logits)
        return prob

    def audit(self) -> dict:
        return {
            "config": dict(self.config),
            "config_hash": self.config_hash(),
            "semantic_cols": list(self.semantic_cols_),
            "n_semantic_cols": len(self.semantic_cols_),
            "interaction_pairs": [list(p) for p in self.interaction_pairs_],
            "n_interactions": len(self.interaction_pairs_),
            "feature_names": list(self.feature_names_),
            "feature_budget": {
                "semantic_max": self.max_semantic_cols,
                "interactions_max": self.max_interaction_cols,
                "fits": len(self.semantic_cols_) <= self.max_semantic_cols,
            },
            "monotone_constraints": dict(self.monotone_),
            "base_margin": "logit(base_oof) fold-local; XGB fits residual only",
            "semantic_only": True,
        }


def fit_base_oof_logits(
    train_domains: np.ndarray,
    y_train: np.ndarray,
    base_fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    *,
    n_splits: int = 2,
    seed: int = SEED,
) -> tuple[np.ndarray, list[dict]]:
    """Fold-local base OOF logits on train (for residual base_margin).

    ``base_fit_predict(train_domains, y_train, eval_domains) -> prob``.
    Returns ``(oof_logits, fold_meta)``.
    """
    n = len(train_domains)
    y = np.asarray(y_train)
    C = y.shape[1]
    if n_splits < 2 or n_splits > n:
        raise ValueError("invalid n_splits for base OOF")
    strat_labels = np.where(y.argmax(axis=1) >= 0, y.argmax(axis=1), 0)
    counts = np.bincount(strat_labels, minlength=C)
    if counts[counts > 0].min() >= n_splits:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(n), strat_labels))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = list(splitter.split(np.zeros(n)))
    oof = np.zeros((n, C), dtype=np.float64)
    meta = []
    for k, (tr, va) in enumerate(folds):
        prob = np.asarray(base_fit_predict(train_domains[tr], y[tr],
                                           train_domains[va]), dtype=np.float64)
        if prob.shape != (len(va), C):
            raise ValueError(f"base fold {k} returned shape {prob.shape}")
        if not np.isfinite(prob).all():
            raise ValueError(f"base fold {k} returned non-finite probabilities")
        oof[va] = prob
        meta.append({"fold": k, "n_train": int(len(tr)), "n_val": int(len(va))})
    return prob_to_logit(oof), meta


# --------------------------------------------------------------------------
# rule layer (rare precise tags: support < 30 -> logit bias / score floor)
# --------------------------------------------------------------------------
@dataclass
class RuleSpec:
    rule_id: str
    class_index: int
    hit_col: str
    delta: float | None = None
    mode: str = "bias"          # "bias" (logit bias) or "floor" (score floor / 置顶)
    floor_prob: float = 0.5
    direction: int = 1
    min_support: int = 1
    max_support_exclusive: int = 30
    min_precision: float = 0.5
    min_lift: float = 1.5
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id, "class_index": int(self.class_index),
            "hit_col": self.hit_col, "delta": self.delta, "mode": self.mode,
            "floor_prob": float(self.floor_prob), "direction": int(self.direction),
            "min_support": int(self.min_support),
            "max_support_exclusive": int(self.max_support_exclusive),
            "min_precision": float(self.min_precision),
            "min_lift": float(self.min_lift), "note": self.note,
        }


def partition_tag_columns(
    tags_train: pd.DataFrame, max_support_exclusive: int = 30,
) -> tuple[list[str], list[str], dict[str, int]]:
    """Route tags by support: >=30 -> tree features; <30 -> rule layer only."""
    supports = {
        str(c): int((tags_train[c].fillna(0).to_numpy() > 0).sum())
        for c in tags_train.columns
    }
    tree_cols = [c for c, s in supports.items() if s >= max_support_exclusive]
    rare_cols = [c for c, s in supports.items() if s < max_support_exclusive]
    return tree_cols, rare_cols, supports


class RuleLayer:
    """Audited logit-bias / score-floor rule layer for rare precise tags."""

    def __init__(self, specs: list[RuleSpec], *, n_classes: int = N_LABELS):
        self.specs = list(specs)
        self.n_classes = int(n_classes)
        self.audit_: dict | None = None
        self.active_: list[dict] = []

    def fit(self, y_train: np.ndarray, tags_train: pd.DataFrame) -> dict:
        y = np.asarray(y_train)
        if y.ndim != 2 or y.shape[1] != self.n_classes:
            raise ValueError(f"y_train must have shape (n, {self.n_classes})")
        if len(tags_train) != y.shape[0]:
            raise ValueError("tags_train rows must align with y_train")
        rules_audit = []
        active = []
        for spec in self.specs:
            if spec.hit_col not in tags_train.columns:
                raise ValueError(f"rule {spec.rule_id!r}: hit_col {spec.hit_col!r} missing")
            if not (0 <= int(spec.class_index) < self.n_classes):
                raise ValueError(f"rule {spec.rule_id!r}: bad class_index {spec.class_index}")
            if spec.mode not in ("bias", "floor"):
                raise ValueError(f"rule {spec.rule_id!r}: unknown mode {spec.mode!r}")
            hit = tags_train[spec.hit_col].fillna(0).to_numpy(dtype=np.float64) > 0
            yj = y[:, int(spec.class_index)].astype(bool)
            support = int(hit.sum())
            positives = int(np.count_nonzero(hit & yj))
            precision = (positives / support) if support else 0.0
            base_rate = float(yj.mean()) if yj.size else 0.0
            lift = (precision / base_rate) if base_rate > 0 and support else 0.0
            reasons = []
            rare = support < int(spec.max_support_exclusive)
            if support < int(spec.min_support):
                reasons.append("below_min_support")
            if not rare:
                reasons.append(f"not_rare_support_ge_{spec.max_support_exclusive}")
            if precision < float(spec.min_precision):
                reasons.append("low_precision")
            if lift < float(spec.min_lift):
                reasons.append("low_lift")
            accepted = not reasons
            auto_delta = None
            if spec.mode == "bias":
                pr = min(max(precision, 1e-6), 1 - 1e-6)
                br = min(max(base_rate, 1e-6), 1 - 1e-6)
                auto_delta = float(
                    int(spec.direction) * (math.log(pr / (1 - pr)) - math.log(br / (1 - br))))
            eff_delta = (float(spec.delta) if spec.delta is not None else auto_delta) \
                if spec.mode == "bias" else None
            rec = {
                **spec.to_dict(),
                "support": support,
                "positives": positives,
                "precision": float(precision),
                "base_rate": float(base_rate),
                "lift": float(lift),
                "rare": bool(rare),
                "accepted": bool(accepted),
                "reason_codes": reasons or ["accepted"],
                "effective_delta": eff_delta,
            }
            rules_audit.append(rec)
            if accepted:
                active.append(rec)
        self.audit_ = {
            "n_rules": len(self.specs),
            "n_accepted": len(active),
            "rare_support_lt": int(self.specs[0].max_support_exclusive if self.specs else 30),
            "rules": rules_audit,
            "note": "rare precise tags enter the rule layer (logit bias / score floor) "
                    "and are excluded from tree features; audit lists support/precision/lift.",
        }
        self.audit_["rule_layer_hash"] = sha256_canonical(
            [{k: r[k] for k in ("rule_id", "class_index", "hit_col", "mode",
                                "effective_delta", "floor_prob", "accepted")} for r in rules_audit]
        )
        self.active_ = active
        return self.audit_

    def apply(self, base_logits: np.ndarray, tags: pd.DataFrame) -> np.ndarray:
        if self.audit_ is None:
            raise RuntimeError("RuleLayer is not fitted")
        z = np.array(base_logits, dtype=np.float64, copy=True)
        if z.ndim != 2 or z.shape[1] != self.n_classes:
            raise ValueError(f"base_logits must have shape (n, {self.n_classes})")
        if len(tags) != z.shape[0]:
            raise ValueError("tags rows must align with base_logits")
        for rule in self.active_:
            col = rule["hit_col"]
            if col not in tags.columns:
                raise ValueError(f"tag column {col!r} missing from tags")
            hit = tags[col].fillna(0).to_numpy(dtype=np.float64) > 0
            c = int(rule["class_index"])
            if rule["mode"] == "bias":
                z[hit, c] += float(rule["effective_delta"])
            else:  # floor ("置顶" within class)
                floor = float(self.audit_floor(rule))
                z[hit, c] = np.maximum(z[hit, c], floor)
        return z

    @staticmethod
    def audit_floor(rule: dict) -> float:
        p = min(max(float(rule["floor_prob"]), 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))

    def predict_proba(self, base_logits: np.ndarray, tags: pd.DataFrame) -> np.ndarray:
        return logit_to_prob(self.apply(base_logits, tags))


# --------------------------------------------------------------------------
# gates (annex §7 P1 / §8.3 acceptance)
# --------------------------------------------------------------------------
def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def judge_p1(
    delta: dict, ci_low: dict, mde80: dict, *,
    primary: str = "macro_f1",
    min_effect: float = 0.01,
    guardrail_metrics: tuple[str, ...] = ("micro_f1", "mAP"),
    guardrail_floor: float = -0.01,
    per_class_delta: dict | None = None,
    per_class_disaster: float = -0.05,
) -> dict:
    """Annex §7 P1 mechanical gate on the paired Δ of frozen candidate-base."""
    d = delta.get(primary)
    lo = ci_low.get(primary)
    mde = mde80.get(primary)
    checks = {
        "ci_lower_gt_zero": bool(_finite(lo) and float(lo) > 0.0),
        "delta_ge_min_effect": bool(_finite(d) and float(d) >= min_effect),
        "delta_ge_mde80": bool(_finite(d) and _finite(mde) and float(d) >= float(mde)),
        "delta_ge_max_min_effect_mde80": bool(
            _finite(d) and _finite(mde) and float(d) >= max(min_effect, float(mde))),
        "guardrails": {},
    }
    guard_ok = True
    for m in guardrail_metrics:
        dm = delta.get(m)
        lom = ci_low.get(m)
        passes = bool(_finite(lom) and float(lom) >= guardrail_floor)
        guard_ok = guard_ok and passes
        checks["guardrails"][m] = {
            "delta": float(dm) if _finite(dm) else None,
            "ci_low": float(lom) if _finite(lom) else None,
            "floor": guardrail_floor,
            "passes": passes,
        }
    passed = bool(
        checks["ci_lower_gt_zero"] and checks["delta_ge_max_min_effect_mde80"] and guard_ok)
    disasters = {
        k: float(v) for k, v in (per_class_delta or {}).items()
        if _finite(v) and float(v) < per_class_disaster
    }
    return {
        "gate": "P1",
        "passed": passed,
        "primary_metric": primary,
        "checks": checks,
        "per_class_disaster_flags": disasters,
        "per_class_disaster_threshold": per_class_disaster,
        "note": "per-class disaster flags are descriptive, not a gate criterion (annex §7 P1.4)",
    }


def judge_p1_from_paired(paired: dict, **kwargs) -> dict:
    return judge_p1(
        paired["delta"], paired["ci_low"], paired["mde80"],
        primary=paired.get("primary_metric", "macro_f1"),
        per_class_delta=paired.get("per_class_f1_delta"), **kwargs)


def judge_acceptance(
    delta: dict, ci_low: dict, *,
    primary: str = "macro_f1",
    ci_floor: float = -0.005,
    guardrail_metrics: tuple[str, ...] = ("micro_f1", "mAP"),
    guardrail_floor: float = -0.01,
    per_class_delta: dict | None = None,
    per_class_disaster: float = -0.05,
) -> dict:
    """Annex §8.3 discovery acceptance gate (vs current main on val/nested)."""
    d = delta.get(primary)
    lo = ci_low.get(primary)
    checks = {
        "delta_point_gt_zero": bool(_finite(d) and float(d) > 0.0),
        "ci_lower_gt_floor": bool(_finite(lo) and float(lo) > ci_floor),
        "ci_floor": ci_floor,
        "guardrails": {},
    }
    guard_ok = True
    for m in guardrail_metrics:
        dm = delta.get(m)
        lom = ci_low.get(m)
        passes = bool(_finite(lom) and float(lom) >= guardrail_floor)
        guard_ok = guard_ok and passes
        checks["guardrails"][m] = {
            "delta": float(dm) if _finite(dm) else None,
            "ci_low": float(lom) if _finite(lom) else None,
            "floor": guardrail_floor,
            "passes": passes,
        }
    passed = bool(checks["delta_point_gt_zero"] and checks["ci_lower_gt_floor"] and guard_ok)
    disasters = {
        k: float(v) for k, v in (per_class_delta or {}).items()
        if _finite(v) and float(v) < per_class_disaster
    }
    return {
        "gate": "acceptance",
        "passed": passed,
        "primary_metric": primary,
        "checks": checks,
        "per_class_disaster_flags": disasters,
    }


def judge_acceptance_from_paired(paired: dict, **kwargs) -> dict:
    return judge_acceptance(
        paired["delta"], paired["ci_low"],
        primary=paired.get("primary_metric", "macro_f1"),
        per_class_delta=paired.get("per_class_f1_delta"), **kwargs)


# --------------------------------------------------------------------------
# dry-run (train/val sample only; never touches test)
# --------------------------------------------------------------------------
MOCK_SEMANTIC_KEYWORDS = [
    "kids", "teen", "news", "sport", "game", "health", "shop", "travel",
    "art", "music", "science", "bank",
]


def build_mock_semantic_tags(domains: np.ndarray) -> pd.DataFrame:
    """Deterministic label-free keyword hits (mock semantic block for plumbing)."""
    s = pd.Series(domains).astype(str).str.lower()
    return pd.DataFrame({
        f"mock_kw_{w}": s.str.contains(w, regex=False).astype(np.float32).to_numpy()
        for w in MOCK_SEMANTIC_KEYWORDS
    })


def _domain_bucket(domains: np.ndarray, mod: int = 10) -> np.ndarray:
    return np.array([
        int(hashlib.sha256(str(d).encode("utf-8")).hexdigest()[:8], 16) % mod == 0
        for d in domains
    ], dtype=bool)


def build_mock_rare_tags(
    train_domains: np.ndarray, y_train: np.ndarray,
    val_domains: np.ndarray, class_index: int = 6, mod: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Fixture-only mock rare tag (train-label-derived; NOT C3 semantics).

    Train tag hits only bucket rows of ``class_index``; val tag hits the
    domain-hash bucket (so on val the tag is effectively random/rare).  Used
    only to exercise RuleLayer audit + apply in the dry run.
    """
    b_tr = _domain_bucket(train_domains, mod)
    b_va = _domain_bucket(val_domains, mod)
    hit_tr = (b_tr & (y_train[:, class_index] == 1)).astype(np.float32)
    hit_va = b_va.astype(np.float32)
    col = f"mock_rare_class{class_index}"
    tags_tr = pd.DataFrame({col: hit_tr})
    tags_va = pd.DataFrame({col: hit_va})
    return tags_tr, tags_va, b_va.mean()


def run_dry_run(
    *,
    n_train_per_class: int = 40,
    n_val_per_class: int = 25,
    bootstrap_B: int = 2000,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    seed: int = SEED,
    data_dir: Path | str | None = None,
    out_path: Path | str | None = DRYRUN_OUT,
    freeze_dir: Path | str | None = DRYRUN_DIR,
    verbose: bool = True,
    verify_data: bool = True,
) -> dict:
    """End-to-end plumbing dry run on small train/val samples (NO test read)."""
    t0 = time.time()
    real_ledger_before = ledger_count(LEDGER_PATH, dataset="curlie")
    # 1) discovery load (train/validation only; fingerprints verified)
    disc = load_curlie_discovery(data_dir=data_dir, verify=verify_data)
    train_full, val_full = disc["train"], disc["validation"]
    train = sample_curlie_split(train_full, n_per_class=n_train_per_class, seed=seed)
    val = sample_curlie_split(val_full, n_per_class=n_val_per_class, seed=seed + 1)
    if verbose:
        print(f"[dry-run] train sample={train.n_rows} val sample={val.n_rows} "
              f"(from real train/val {train_full.n_rows}/{val_full.n_rows})", flush=True)

    # 2) baseline family runner (quick config on the sample)
    sel = SelectionCounter()
    cfg = dict(BASELINE_CONFIG_DRYRUN)
    baselines = run_baseline_family(
        train, val, model_ids=list(BASELINE_IDS), config=cfg, seed=seed,
        bootstrap_B=None, return_probs=True, selection_counter=sel,
    )
    probs = baselines.pop("prob_arrays")
    if verbose:
        for mid, rec in baselines["models"].items():
            print(f"[dry-run] {mid:<12} val macro-F1={rec['point']['metrics']['macro_f1']:.4f} "
                  f"mAP={rec['point']['metrics']['mAP']:.4f} ({rec['fit_predict_s']}s)",
                  flush=True)

    # 3) residual stage demo: base = B_word (quick config), inner OOF logits
    base_id = "B_word"
    base_opts = baselines["models"][base_id]["selected_options"]

    def _base_fp(dom_tr, y_tr, dom_te):
        p, _ = fit_baseline_predict(
            base_id, dom_tr, y_tr, dom_te, config=cfg, options=base_opts,
            cache=None, seed=seed)
        return p

    base_oof_logits, base_folds = fit_base_oof_logits(
        train.domains, train.y, _base_fp, n_splits=2, seed=seed)
    base_val_prob = probs[base_id]
    base_val_logits = prob_to_logit(base_val_prob)
    res_cfg = dict(RESIDUAL_DRYRUN)
    mock_tr = build_mock_semantic_tags(train.domains)
    mock_va = build_mock_semantic_tags(val.domains)
    residual = ResidualStage(res_cfg).fit(mock_tr, train.y, base_oof_logits)
    resid_val_logits, resid_val_prob = residual.predict_components(mock_va, base_val_logits)
    resid_th = ev.select_thresholds_multilabel(val.y, resid_val_prob)
    resid_point = ev.evaluate_multilabel(
        val.y, resid_val_prob, thresholds=resid_th, labels=LABEL_NAMES,
        y_single=val.y_single)
    base_val_th = np.asarray(baselines["models"][base_id]["thresholds"], dtype=np.float64)
    paired_resid = ev.paired_delta_multilabel(
        val.y, resid_val_prob, base_val_prob, thresholds_a=resid_th,
        thresholds_b=base_val_th, labels=LABEL_NAMES, y_single=val.y_single,
        B=bootstrap_B, seed=bootstrap_seed)
    sel.record("residual_configs_fit", 1, {"config": res_cfg})
    if verbose:
        print(f"[dry-run] residual vs {base_id}: Δmacro-F1="
              f"{paired_resid['delta']['macro_f1']:.4f} "
              f"[{paired_resid['ci_low']['macro_f1']:.4f}, "
              f"{paired_resid['ci_high']['macro_f1']:.4f}]", flush=True)

    # 4) rule layer demo (mock rare precise tag, class 6 = Kids and Teens)
    class_idx = 6
    tags_tr, tags_va, _bucket_rate = build_mock_rare_tags(
        train.domains, train.y, val.domains, class_index=class_idx, mod=5)
    tree_cols, rare_cols, supports = partition_tag_columns(tags_tr, 30)
    specs = [RuleSpec(
        rule_id="mock_rare_rule", class_index=class_idx,
        hit_col=tags_tr.columns[0], direction=1, min_support=1,
        max_support_exclusive=30, min_precision=0.8, min_lift=2.0,
        note="dry-run mock rare tag (train-label-derived fixture; NOT C3 semantics)",
    )]
    rule_layer = RuleLayer(specs)
    rule_audit = rule_layer.fit(train.y, tags_tr)
    sel.record("rule_specs_evaluated", len(specs), {"class_index": class_idx})
    rule_val_logits = rule_layer.apply(resid_val_logits, tags_va)
    rule_val_prob = logit_to_prob(rule_val_logits)
    rule_th = ev.select_thresholds_multilabel(val.y, rule_val_prob)
    rule_point = ev.evaluate_multilabel(
        val.y, rule_val_prob, thresholds=rule_th, labels=LABEL_NAMES,
        y_single=val.y_single)
    paired_rule = ev.paired_delta_multilabel(
        val.y, rule_val_prob, resid_val_prob, thresholds_a=rule_th,
        thresholds_b=resid_th, labels=LABEL_NAMES, y_single=val.y_single,
        B=bootstrap_B, seed=bootstrap_seed)

    # 5) gates (dry-run fixture: functional check only, NOT scientific)
    strongest_id = (baselines.get("strongest_classic_baseline") or {}).get("id")
    paired_strong_vs_maj = None
    gate_strong = None
    if strongest_id and "B_maj" in probs and strongest_id != "B_maj":
        th_s = np.asarray(baselines["models"][strongest_id]["thresholds"], dtype=np.float64)
        th_m = np.asarray(baselines["models"]["B_maj"]["thresholds"], dtype=np.float64)
        paired_strong_vs_maj = ev.paired_delta_multilabel(
            val.y, probs[strongest_id], probs["B_maj"], thresholds_a=th_s,
            thresholds_b=th_m, labels=LABEL_NAMES, y_single=val.y_single,
            B=bootstrap_B, seed=bootstrap_seed)
        gate_strong = judge_p1_from_paired(paired_strong_vs_maj)
    gate_resid_p1 = judge_p1_from_paired(paired_resid)
    gate_resid_accept = judge_acceptance_from_paired(paired_resid)
    gate_rule_accept = judge_acceptance_from_paired(paired_rule)
    gate_resid_p1["note"] += "; dry-run sample numbers are NOT a scientific verdict"
    gate_resid_accept["note"] = "dry-run sample numbers are NOT a scientific verdict"
    gate_rule_accept["note"] = "dry-run sample numbers are NOT a scientific verdict"

    # 6) freeze build + validate (dry-run cache dir; real freeze path untouched)
    fdir = Path(freeze_dir) if freeze_dir is not None else DRYRUN_DIR
    fdir.mkdir(parents=True, exist_ok=True)
    freeze_path = fdir / "curlie_method_freeze.json"
    candidate = {
        "name": "dryrun_mock_residual_rule",
        "thresholds": [float(x) for x in rule_th],
        "semantic_tags_hash": sha256_canonical(
            {"mock_cols": list(mock_tr.columns), "note": "dry-run fixture"}),
        "residual_stage_hash": residual.audit()["config_hash"],
        "rule_layer_hash": rule_audit["rule_layer_hash"],
        "seed_set": [seed],
        "note": "dry-run fixture candidate (mock tags); NOT a real candidate",
    }
    reg = {}
    for mid, rec in baselines["models"].items():
        reg[mid] = {"thresholds": rec["thresholds"],
                    "thresholds_hash": rec["thresholds_hash"]}
    reg["candidate"] = {"thresholds": [float(x) for x in rule_th]}
    strongest_block = {
        "id": strongest_id or "B_maj",
        "thresholds": (baselines["models"][strongest_id]["thresholds"]
                       if strongest_id else baselines["models"]["B_maj"]["thresholds"]),
        "thresholds_hash": (baselines["models"][strongest_id]["thresholds_hash"]
                            if strongest_id else baselines["models"]["B_maj"]["thresholds_hash"]),
        "selection_metric": "val macro-F1 @ val-tuned thresholds (dry-run sample)",
    }
    freeze = build_method_freeze(
        candidate=candidate,
        strongest_classic_baseline=strongest_block,
        data_fingerprints=default_data_fingerprints(),
        selection_count=sel.to_dict(),
        controls={"note": "dry run: no placebo/lexical controls fitted"},
        reference_line_B_emb=baselines["models"]["B_emb"] | {"note": "dry-run B_emb approx"},
        branches=[{"branch": "dry_run", "note": "not a scientific run"}],
        thresholds_registry=reg,
        signoff={"signed_by": "DRY_RUN_FIXTURE",
                 "signed_at_utc": now_utc(),
                 "note": "synthetic dry-run signoff; NOT an A5 signature"},
    )
    write_method_freeze(freeze_path, freeze, allow_overwrite=True)
    freeze_summary = validate_method_freeze(
        freeze_path, require_signoff=True, allow_dry_run_signoff=True)

    # 7) test gate check: discovery access must raise; real ledger must be untouched
    gate_blocked = False
    try:
        load_curlie_split("test", data_dir=data_dir)
    except TestAccessError:
        gate_blocked = True
    if not gate_blocked:
        raise HarnessError("dry-run safety check failed: test split was readable")
    real_ledger_after = ledger_count(LEDGER_PATH, dataset="curlie")
    if real_ledger_after != real_ledger_before:
        raise HarnessError("dry-run modified the real test ledger!")

    c2_report = load_c2_baseline_report()
    result = {
        "schema": DRYRUN_SCHEMA,
        "generated_utc": now_utc(),
        "harness_version": HARNESS_VERSION,
        "dry_run": True,
        "test_labels_read": False,
        "warning": "Dry-run on small per-class samples of real train/validation ONLY; "
                   "all numbers are plumbing/fixture checks, NOT scientific results. "
                   "Test labels were never read.",
        "sample": {
            "train": train.sample_meta,
            "validation": val.sample_meta,
            "train_file_fingerprint": train.sha256_prefix16,
            "validation_file_fingerprint": val.sha256_prefix16,
        },
        "baselines": baselines,
        "residual_stage": {
            "base_id": base_id,
            "base_options": base_opts,
            "base_inner_folds": base_folds,
            "mock_semantic_cols": list(mock_tr.columns),
            "audit": residual.audit(),
            "val_thresholds": [float(x) for x in resid_th],
            "val_thresholds_hash": ev.threshold_vector_hash(resid_th),
            "point": resid_point,
            "paired_vs_base": paired_resid,
        },
        "rule_layer": {
            "audit": rule_audit,
            "partition": {"tree_cols": tree_cols, "rare_cols": rare_cols,
                          "supports": supports},
            "val_thresholds": [float(x) for x in rule_th],
            "val_thresholds_hash": ev.threshold_vector_hash(rule_th),
            "point": rule_point,
            "paired_vs_no_rule": paired_rule,
        },
        "strongest_classic_dryrun": baselines.get("strongest_classic_baseline"),
        "paired_strongest_vs_majority": paired_strong_vs_maj,
        "gates": {
            "strongest_vs_majority_p1_dryrun": gate_strong,
            "residual_vs_base_p1_dryrun": gate_resid_p1,
            "residual_vs_base_acceptance_dryrun": gate_resid_accept,
            "rule_vs_no_rule_acceptance_dryrun": gate_rule_accept,
        },
        "freeze": {
            "path": str(freeze_path),
            "summary": freeze_summary,
            "structure_keys": sorted(freeze.keys()),
            "dry_run_signoff": True,
            "real_freeze_path_untouched": not FREEZE_PATH.exists(),
        },
        "test_gate": {
            "discovery_test_load_raised": gate_blocked,
            "real_ledger_entries_before": real_ledger_before,
            "real_ledger_entries_after": real_ledger_after,
            "real_ledger_path": str(LEDGER_PATH),
        },
        "c2_baseline_report_present": c2_report is not None,
        "c2_baseline_report_adopted": (c2_report.get("strongest_classic_baseline")
                                       if c2_report else None),
        "selection_counter": sel.to_dict(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    payload = to_jsonable(result)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    if verbose:
        print(f"[dry-run] strongest classic={strongest_id} "
              f"macro-F1={baselines['strongest_classic_baseline']['macro_f1']:.4f}; "
              f"freeze validated={freeze_summary['ok']}; "
              f"ledger={real_ledger_before}->{real_ledger_after}; "
              f"runtime={result['runtime_s']}s", flush=True)
        if out_path is not None:
            print(f"[dry-run] wrote {out_path}", flush=True)
    return payload


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m experiments.campaign2.curlie_harness",
        description="Curlie Phase-2 harness: baseline family, residual/rule interfaces, "
                    "pristine-test gate/ledger/freeze validation, test-free dry run.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dry-run", help="train/val sample dry run (never reads test)")
    d.add_argument("--n-train-per-class", type=int, default=40)
    d.add_argument("--n-val-per-class", type=int, default=25)
    d.add_argument("--bootstrap", type=int, default=2000)
    d.add_argument("--seed", type=int, default=SEED)
    d.add_argument("--out", default=str(DRYRUN_OUT))
    d.add_argument("--freeze-dir", default=str(DRYRUN_DIR))

    v = sub.add_parser("validate-freeze", help="validate a method freeze file")
    v.add_argument("--freeze", default=str(FREEZE_PATH))
    v.add_argument("--allow-dry-run-signoff", action="store_true")
    v.add_argument("--no-require-signoff", action="store_true")
    v.add_argument("--expected-test-sha", default=EXPECTED_TEST_SHA256)

    lg = sub.add_parser("ledger-status", help="print test ledger entries / remaining budget")
    lg.add_argument("--ledger", default=str(LEDGER_PATH))
    lg.add_argument("--budget", type=int, default=DEFAULT_TEST_BUDGET)
    return p


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    if args.cmd == "dry-run":
        return run_dry_run(
            n_train_per_class=args.n_train_per_class,
            n_val_per_class=args.n_val_per_class,
            bootstrap_B=args.bootstrap,
            seed=args.seed,
            out_path=args.out,
            freeze_dir=args.freeze_dir,
        )
    if args.cmd == "validate-freeze":
        summary = validate_method_freeze(
            args.freeze,
            expected_test_sha256=args.expected_test_sha or None,
            require_signoff=not args.no_require_signoff,
            allow_dry_run_signoff=args.allow_dry_run_signoff,
        )
        print(json.dumps(to_jsonable(summary), indent=2))
        return summary
    if args.cmd == "ledger-status":
        entries = read_ledger(args.ledger)
        out = {
            "ledger_path": args.ledger,
            "exists": Path(args.ledger).exists(),
            "n_entries": len(entries),
            "curlie_reads": ledger_count(args.ledger, dataset="curlie"),
            "budget": int(args.budget),
            "remaining": max(0, int(args.budget) - ledger_count(args.ledger, dataset="curlie")),
            "entries": entries,
        }
        print(json.dumps(to_jsonable(out), indent=2))
        return out
    raise ValueError(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    main()
