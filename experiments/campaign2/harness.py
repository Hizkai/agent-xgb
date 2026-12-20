"""Phase 2 Round 1 — generic baseline harness (C4).

Lightweight, dataset-agnostic baseline runner for Phase 2 candidate datasets
(PROTOCOL_V3 §3.2 / ARCHITECTURE_V2 §5.2).  One entry point:

    uv run python -m experiments.campaign2.harness --dataset <name> --model <baseline>

What it provides
----------------
* Dataset interface: a pandas DataFrame with a label column, optional
  text/url/host/token fields, numeric/tabular columns, an optional embedding
  column, plus optional group / time / id columns.  Built-in toy datasets:
  ``toy_digits`` (sklearn digits, multiclass tabular), ``toy_synthetic``
  (deterministic text + URL + numeric + embedding + group + time fixture),
  ``toy_sms_spam`` (UCI SMS Spam Collection, 203 KB public download).  Local
  CSV/parquet/JSONL files can be passed directly, and any dataset registered
  in ``results/campaign2/datasets.json`` can be addressed by name.
* Baseline family (protocol IDs in parentheses):
    - ``majority`` (B_maj)        : training-fold class priors
    - ``num_lr`` (B_num)          : numeric only -> median-impute + scale + LR
    - ``num_xgb`` (B_num_xgb)     : numeric only -> XGB (frozen defaults)
    - ``tfidf_lr`` (B_tfidf)      : word TF-IDF (1,2) -> logistic regression
    - ``tfidf_xgb`` (B_bow_xgb)   : word TF-IDF (1,2) -> XGB
    - ``strong`` (B_strong)       : word(1,2)+char_wb(3,5) TF-IDF -> XGB
    - ``emb_lr`` (B_emb)          : frozen embeddings -> LR (precomputed
                                    ``embedding``/``emb_*`` columns, or
                                    ``--emb-model`` if sentence-transformers
                                    is installed; heavy optional dep)
  Every vectorizer / imputer / scaler / model is fit inside the training fold
  only (fold-local); nothing reads the validation fold labels for fitting.
* Evaluation: ``agentxgb.evaluation`` (binary v1 untouched; generic v2 API
  ``evaluate_generic`` / ``single_ci_generic`` / ``paired_delta_generic``):
  configurable primary metric (roc_auc / average_precision / accuracy / f1 /
  macro_f1), stratified / group / time CV, paired bootstrap CI + SE_Δ +
  MDE80 (2.8·SE_Δ), optional group-cluster bootstrap, B >= 2000, seed
  20261220, model/fold seed 42.
* Splits: ``stratified`` (StratifiedKFold), ``group`` (StratifiedGroupKFold,
  entity-disjoint), ``time`` (TimeSeriesSplit on ascending time; initial rows
  have no OOF prediction and are excluded from the evaluated mask).
* Output: human summary by default; JSON with ``--out path.json``.

This file is Phase 2 R1 harness plumbing, not a confirmatory analysis: no
pristine-test gate / ledger / freeze machinery lives here (those are separate
R0 deliverables under PROTOCOL_V3 §6).  Never point this harness at a locked
confirmation set.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GroupKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agentxgb import BOOTSTRAP_SEED, SEED, evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".cache" / "campaign2"
REGISTRY_PATH = PROJECT_ROOT / "results" / "campaign2" / "datasets.json"

# Frozen XGB defaults reused from agentxgb.baselines.XGB_PARAMS (docs/metrics.md v1).
XGB_DEFAULTS = dict(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=8,
)
_XGB_OVERRIDABLE = tuple(XGB_DEFAULTS)

ALL_MODELS = ("majority", "num_lr", "num_xgb", "tfidf_lr", "tfidf_xgb", "strong", "emb_lr")
MODEL_ALIASES = {
    "b_maj": "majority",
    "b_num": "num_lr",
    "b_num_xgb": "num_xgb",
    "b_tfidf": "tfidf_lr",
    "b_bow_xgb": "tfidf_xgb",
    "b_strong": "strong",
    "b_emb": "emb_lr",
}
MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    "majority": {},
    "num_lr": {"C": 1.0},
    "num_xgb": {},
    "tfidf_lr": {"char": False, "C": 1.0, "min_df": 1, "max_word_features": 50000},
    "tfidf_xgb": {"char": False, "min_df": 1, "max_word_features": 30000},
    "strong": {"char": True, "min_df": 1, "max_word_features": 50000,
               "max_char_features": 50000},
    "emb_lr": {"C": 1.0},
}

_KNOWN_TEXT_COLS = (
    "text", "url", "host", "hosts", "tokens", "token", "title", "description",
    "subject", "body", "content", "domain", "path",
)
_EMB_PREFIX = "emb_"


# --------------------------------------------------------------------------
# dataset container / schema inference / loaders
# --------------------------------------------------------------------------
def _as_list(value) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        items = [v.strip() for v in value.split(",")]
        return [v for v in items if v]
    return [str(v) for v in value]


@dataclass
class Dataset:
    """A tabular classification dataset with optional text/URL/group/time fields."""

    name: str
    df: pd.DataFrame
    label_col: str = "label"
    text_cols: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)
    group_col: str | None = None
    time_col: str | None = None
    id_col: str | None = None
    emb_cols: list[str] = field(default_factory=list)
    classes_: np.ndarray = field(init=False)
    y: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.df = self.df.reset_index(drop=True)
        if self.label_col not in self.df.columns:
            raise ValueError(f"label column {self.label_col!r} not in DataFrame")
        labels = self.df[self.label_col]
        if labels.isna().any():
            raise ValueError(f"label column {self.label_col!r} contains NaN")
        classes = np.sort(pd.unique(labels))
        if classes.size < 2:
            raise ValueError("dataset needs >= 2 classes")
        self.classes_ = classes
        codes = pd.Categorical(labels, categories=list(classes), ordered=True).codes
        self.y = np.asarray(codes, dtype=np.int64)
        for col in self.text_cols + self.num_cols + self.emb_cols:
            if col not in self.df.columns:
                raise ValueError(f"column {col!r} not in DataFrame")

    # -- basic properties ------------------------------------------------
    @property
    def n_rows(self) -> int:
        return int(self.df.shape[0])

    @property
    def n_classes(self) -> int:
        return int(self.classes_.size)

    @property
    def is_binary(self) -> bool:
        return self.n_classes == 2

    @property
    def sample_ids(self) -> np.ndarray:
        if self.id_col and self.id_col in self.df.columns:
            return self.df[self.id_col].to_numpy()
        return np.arange(self.n_rows)

    # -- feature accessors ----------------------------------------------
    def text_series(self, df: pd.DataFrame | None = None) -> pd.Series:
        if not self.text_cols:
            raise ValueError("dataset has no text_cols")
        frame = self.df if df is None else df
        parts = [frame[c].fillna("").astype(str) for c in self.text_cols]
        s = parts[0]
        for p in parts[1:]:
            s = s + " " + p
        return s

    def numeric_matrix(self, df: pd.DataFrame | None = None) -> np.ndarray:
        if not self.num_cols:
            raise ValueError("dataset has no num_cols")
        frame = self.df if df is None else df
        return (
            frame[self.num_cols]
            .apply(pd.to_numeric, errors="coerce")
            .to_numpy(dtype=np.float64)
        )

    def embedding_matrix(self, df: pd.DataFrame | None = None) -> np.ndarray | None:
        frame = self.df if df is None else df
        if self.emb_cols:
            return (
                frame[self.emb_cols]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=np.float64)
            )
        if "embedding" in frame.columns:
            vals = frame["embedding"].tolist()
            if not vals:
                return np.zeros((0, 0))
            arr = [np.asarray(v, dtype=np.float64) for v in vals]
            shapes = {a.shape for a in arr}
            if len(shapes) != 1 or len(next(iter(shapes))) != 1:
                raise ValueError("'embedding' column must hold 1-D arrays of equal length")
            return np.vstack(arr)
        return None

    # -- summary ---------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        counts = {
            str(self.classes_[i]): int((self.y == i).sum()) for i in range(self.n_classes)
        }
        out: dict[str, Any] = {
            "name": self.name,
            "label_col": self.label_col,
            "n_rows": self.n_rows,
            "n_classes": self.n_classes,
            "class_counts": counts,
            "text_cols": list(self.text_cols),
            "num_cols": list(self.num_cols),
            "emb_cols": list(self.emb_cols),
            "has_embedding": self.embedding_matrix() is not None,
            "group_col": self.group_col,
            "time_col": self.time_col,
            "id_col": self.id_col,
        }
        if self.is_binary:
            out["n_pos"] = int((self.y == 1).sum())
            out["pos_rate"] = float((self.y == 1).mean())
        return out


def make_dataset(
    name: str,
    df: pd.DataFrame,
    label_col: str = "label",
    text_cols=None,
    num_cols=None,
    group_col: str | None = None,
    time_col: str | None = None,
    id_col: str | None = None,
    emb_cols=None,
    limit: int | None = None,
) -> Dataset:
    """Build a :class:`Dataset`, inferring text / numeric / embedding columns."""
    df = df.copy()
    if limit is not None:
        df = df.head(int(limit)).copy()
    text_cols = _as_list(text_cols)
    num_cols = _as_list(num_cols)
    emb_cols = _as_list(emb_cols)
    for col_name, col in (
        ("label_col", label_col),
        ("group_col", group_col),
        ("time_col", time_col),
        ("id_col", id_col),
    ):
        if col is not None and col not in df.columns:
            raise ValueError(f"{col_name}={col!r} not in DataFrame")
    meta = {c for c in (label_col, group_col, time_col, id_col) if c is not None}

    # embeddings: explicit cols, else emb_* numeric cols; an object column named
    # "embedding" holding per-row arrays is detected separately by embedding_matrix()
    if emb_cols is None:
        emb_cols = [
            c for c in df.columns
            if c not in meta and c != label_col and c.lower().startswith(_EMB_PREFIX)
            and pd.api.types.is_numeric_dtype(df[c])
        ]
    # text: explicit, else known names, else remaining object/string/category cols
    if text_cols is None:
        text_cols = [
            c for c in df.columns
            if c not in meta and c not in emb_cols and c.lower() in _KNOWN_TEXT_COLS
        ]
        if not text_cols:
            text_cols = [
                c for c in df.columns
                if c not in meta and c not in emb_cols
                and c.lower() != "embedding"
                and (
                    pd.api.types.is_object_dtype(df[c])
                    or pd.api.types.is_string_dtype(df[c])
                    or isinstance(df[c].dtype, pd.CategoricalDtype)
                )
            ]
    # numeric: explicit, else all numeric non-meta, non-embedding, non-text cols
    if num_cols is None:
        excluded = meta | set(text_cols) | set(emb_cols) | {"embedding"}
        num_cols = [
            c for c in df.columns
            if c not in excluded and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
        ]
    else:
        num_cols = [c for c in num_cols if c not in set(text_cols)]
    return Dataset(
        name=name, df=df, label_col=label_col, text_cols=list(text_cols),
        num_cols=list(num_cols), group_col=group_col, time_col=time_col,
        id_col=id_col, emb_cols=list(emb_cols),
    )


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"unsupported table suffix {suffix!r} for {path}")


def load_toy_digits() -> Dataset:
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    df = pd.DataFrame(X, columns=[f"pixel_{i}" for i in range(X.shape[1])])
    df.insert(0, "id", [f"digit{i}" for i in range(len(df))])
    df["label"] = y.astype(int)
    return make_dataset(
        "toy_digits", df, label_col="label",
        text_cols=[], num_cols=[c for c in df.columns if c.startswith("pixel_")],
        id_col="id",
    )


def load_toy_synthetic(n: int = 480, seed: int = 0) -> Dataset:
    """Deterministic text + URL + host + numeric + embedding + group + time fixture."""
    rng = np.random.default_rng(seed)
    n_groups = max(10, n // 8)
    topic = rng.integers(0, 2, size=n)
    group_latent = rng.normal(0, 1, size=n_groups)
    g_idx = np.minimum(np.arange(n) // max(1, n // n_groups), n_groups - 1)
    g_lat = group_latent[g_idx]
    flip = rng.random(n) < 0.08
    y = (topic ^ flip).astype(int)

    shared = ["account", "today", "please", "update", "status", "team", "notice", "record"]
    pos_phrases = ["invoice payment overdue wire transfer", "billing receipt tax refund payment"]
    neg_phrases = ["holiday flight hotel travel booking", "vacation beach ticket itinerary"]
    texts, urls, hosts = [], [], []
    for i in range(n):
        phrase = (pos_phrases if topic[i] else neg_phrases)[int(rng.integers(0, 2))]
        filler = " ".join(rng.choice(shared, size=3).tolist())
        texts.append(f"{phrase} {filler}")
        core = "pay" if topic[i] else "shop"
        kind = "invoice" if topic[i] else "catalog"
        tok = str(rng.choice(["alpha", "beta", "gamma", "delta", "omega"]))
        host = f"{core}.example.com"
        hosts.append(host)
        urls.append(f"https://{host}/{kind}/{tok}-{int(rng.integers(0, 50))}")

    amount = np.abs(rng.normal(50, 20, size=n)) + 25 * topic + 5 * g_lat
    hour = rng.integers(0, 24, size=n).astype(float)
    n_events = rng.poisson(8, size=n).astype(float)
    emb = np.column_stack([
        1.5 * topic + 0.4 * rng.normal(size=n),
        g_lat + 0.5 * rng.normal(size=n),
        rng.normal(size=n),
        rng.normal(size=n),
    ])
    df = pd.DataFrame({
        "id": [f"syn{i:04d}" for i in range(n)],
        "text": texts,
        "url": urls,
        "host": hosts,
        "amount": amount,
        "hour": hour,
        "n_events": n_events,
        "group": [f"g{int(g):03d}" for g in g_idx],
        "time": np.arange(n),
        "embedding": [emb[i] for i in range(n)],
        "label": y,
    })
    return make_dataset(
        "toy_synthetic", df, label_col="label",
        text_cols=["text", "url", "host"], num_cols=["amount", "hour", "n_events"],
        group_col="group", time_col="time", id_col="id",
    )


SMS_SPAM_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SMS_SPAM_LICENSE = "CC BY 4.0 (UCI ML Repository dataset 228)"


def load_toy_sms_spam(cache_dir: Path | None = None) -> Dataset:
    """UCI SMS Spam Collection (5574 rows, 747 spam; 203 KB public zip)."""
    cdir = Path(cache_dir) if cache_dir is not None else CACHE_DIR / "sms_spam"
    csv_path = cdir / "sms_spam.csv"
    if not csv_path.exists():
        cdir.mkdir(parents=True, exist_ok=True)
        zip_path = cdir / "sms+spam+collection.zip"
        if not zip_path.exists():
            urllib.request.urlretrieve(SMS_SPAM_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            raw = zf.read("SMSSpamCollection").decode("utf-8", errors="replace")
        rows = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            label, _, text = line.partition("\t")
            rows.append((label.strip(), text))
        df = pd.DataFrame(rows, columns=["label_raw", "text"])
        df["label"] = (df["label_raw"] == "spam").astype(int)
        df.insert(0, "id", [f"sms{i}" for i in range(len(df))])
        df[["id", "text", "label"]].to_csv(csv_path, index=False)
    df = pd.read_csv(csv_path)
    return make_dataset(
        "toy_sms_spam", df, label_col="label", text_cols=["text"],
        num_cols=[], id_col="id",
    )


def load_dataset(name: str, **overrides) -> Dataset:
    """Load a built-in toy dataset, a local table path, or a registry entry.

    Registry: ``results/campaign2/datasets.json`` mapping dataset name ->
    ``{path, label_col, text_cols, num_cols, group_col, time_col, id_col,
    emb_cols, limit}`` (paths relative to project root; ``builtin`` may point
    at a built-in loader name).
    """
    overrides = {k: v for k, v in overrides.items() if v is not None}
    norm = str(name).strip()
    key = norm.lower()
    builtins = {
        "toy_digits": load_toy_digits,
        "digits": load_toy_digits,
        "toy_synthetic": load_toy_synthetic,
        "synthetic": load_toy_synthetic,
        "synthetic_text": load_toy_synthetic,
        "toy_sms_spam": load_toy_sms_spam,
        "sms_spam": load_toy_sms_spam,
    }

    # 1) local table path
    p = Path(norm).expanduser()
    if p.exists() and p.is_file():
        return make_dataset(p.stem, _read_table(p), **overrides)

    # 2) builtin
    if key in builtins:
        ds = builtins[key]()
        if overrides:
            # rebuild with overrides (schema inspection / limiting)
            return make_dataset(
                ds.name, ds.df,
                label_col=overrides.pop("label_col", ds.label_col),
                text_cols=overrides.pop("text_cols", ds.text_cols),
                num_cols=overrides.pop("num_cols", ds.num_cols),
                group_col=overrides.pop("group_col", ds.group_col),
                time_col=overrides.pop("time_col", ds.time_col),
                id_col=overrides.pop("id_col", ds.id_col),
                emb_cols=overrides.pop("emb_cols", ds.emb_cols),
                limit=overrides.pop("limit", None),
            )
        return ds

    # 3) registry
    if REGISTRY_PATH.exists():
        reg = json.loads(REGISTRY_PATH.read_text())
        entry = reg.get(norm) if isinstance(reg, dict) else None
        if entry:
            spec = {k: v for k, v in entry.items()
                    if k in ("path", "builtin", "label_col", "text_cols", "num_cols",
                             "group_col", "time_col", "id_col", "emb_cols", "limit")}
            spec.update(overrides)
            if "builtin" in spec and "path" not in spec:
                return load_dataset(spec.pop("builtin"), **spec)
            if "path" not in spec:
                raise ValueError(f"registry entry {norm!r} needs 'path' or 'builtin'")
            path = Path(spec.pop("path"))
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            return make_dataset(norm, _read_table(path), **spec)

    raise ValueError(
        f"unknown dataset {name!r}; builtins={sorted(set(builtins))}, local paths, "
        f"or registry entries in {REGISTRY_PATH.relative_to(PROJECT_ROOT)}"
    )


# --------------------------------------------------------------------------
# baselines
# --------------------------------------------------------------------------
def _align_proba(proba: np.ndarray, model_classes: np.ndarray,
                 n_classes: int) -> np.ndarray:
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    for j, c in enumerate(np.asarray(model_classes)):
        out[:, int(c)] = proba[:, j]
    return out


def _make_logreg(C: float, max_iter: int, seed: int) -> LogisticRegression:
    """LogisticRegression across sklearn versions (1.10 renamed C -> alpha=1/C)."""
    import inspect

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / float(C), max_iter=int(max_iter),
                                  random_state=seed)
    return LogisticRegression(C=float(C), max_iter=int(max_iter), random_state=seed)


class BaselineModel:
    name = "base"

    def __init__(self, dataset: Dataset, seed: int = SEED, **hp):
        self.dataset = dataset
        self.seed = int(seed)
        self.hp = dict(hp)
        self.classes_ = np.arange(dataset.n_classes)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "BaselineModel":  # pragma: no cover
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class MajorityModel(BaselineModel):
    name = "majority"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "MajorityModel":
        counts = np.bincount(np.asarray(y, dtype=np.int64),
                             minlength=self.dataset.n_classes).astype(np.float64)
        total = counts.sum()
        self.prior_ = (counts / total) if total > 0 else np.full(
            self.dataset.n_classes, 1.0 / self.dataset.n_classes)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return np.tile(self.prior_, (len(df), 1))


class NumLRModel(BaselineModel):
    name = "num_lr"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "NumLRModel":
        self.pipe_ = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clf", _make_logreg(
                float(self.hp.get("C", 1.0)),
                int(self.hp.get("max_iter", 2000)), self.seed)),
        ])
        self.pipe_.fit(self.dataset.numeric_matrix(df), y)
        self.classes_ = np.asarray(self.pipe_.named_steps["clf"].classes_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.pipe_.predict_proba(self.dataset.numeric_matrix(df))
        return _align_proba(proba, self.classes_, self.dataset.n_classes)


class NumXGBModel(BaselineModel):
    name = "num_xgb"

    def _xgb_params(self) -> dict[str, Any]:
        params = {k: v for k, v in XGB_DEFAULTS.items()}
        for k in _XGB_OVERRIDABLE:
            if k in self.hp and self.hp[k] is not None:
                params[k] = self.hp[k]
        params["random_state"] = self.seed
        params["eval_metric"] = "logloss" if self.dataset.n_classes == 2 else "mlogloss"
        return params

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "NumXGBModel":
        self.model_ = xgb.XGBClassifier(**self._xgb_params())
        self.model_.fit(self.dataset.numeric_matrix(df), y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.model_.predict_proba(self.dataset.numeric_matrix(df))
        return _align_proba(proba, self.classes_, self.dataset.n_classes)


def _tfidf_word(hp: dict[str, Any]) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=tuple(hp.get("word_ngram", (1, 2))),
        min_df=int(hp.get("min_df", 1)),
        max_features=int(hp.get("max_word_features", 50000)),
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )


def _tfidf_char(hp: dict[str, Any]) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=tuple(hp.get("char_ngram", (3, 5))),
        min_df=int(hp.get("min_df", 1)),
        max_features=int(hp.get("max_char_features", 50000)),
        sublinear_tf=True,
        lowercase=True,
    )


class _TfidfBase(BaselineModel):
    def _fit_tfidf(self, df: pd.DataFrame):
        texts = self.dataset.text_series(df)
        self.vec_word_ = _tfidf_word(self.hp)
        X = self.vec_word_.fit_transform(texts)
        self.vec_char_ = None
        if bool(self.hp.get("char", False)):
            self.vec_char_ = _tfidf_char(self.hp)
            X = sparse.hstack([X, self.vec_char_.fit_transform(texts)]).tocsr()
        return X

    def _transform_tfidf(self, df: pd.DataFrame):
        texts = self.dataset.text_series(df)
        X = self.vec_word_.transform(texts)
        if self.vec_char_ is not None:
            X = sparse.hstack([X, self.vec_char_.transform(texts)]).tocsr()
        return X


class TfidfLrModel(_TfidfBase):
    name = "tfidf_lr"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "TfidfLrModel":
        X = self._fit_tfidf(df)
        self.clf_ = _make_logreg(
            float(self.hp.get("C", 1.0)),
            int(self.hp.get("max_iter", 2000)), self.seed)
        self.clf_.fit(X, y)
        self.classes_ = np.asarray(self.clf_.classes_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.clf_.predict_proba(self._transform_tfidf(df))
        return _align_proba(proba, self.classes_, self.dataset.n_classes)


class TfidfXgbModel(_TfidfBase):
    name = "tfidf_xgb"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "TfidfXgbModel":
        X = self._fit_tfidf(df)
        params = {k: v for k, v in XGB_DEFAULTS.items()}
        for k in _XGB_OVERRIDABLE:
            if k in self.hp and self.hp[k] is not None:
                params[k] = self.hp[k]
        params["random_state"] = self.seed
        params["eval_metric"] = "logloss" if self.dataset.n_classes == 2 else "mlogloss"
        self.model_ = xgb.XGBClassifier(**params)
        self.model_.fit(X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.model_.predict_proba(self._transform_tfidf(df))
        return _align_proba(proba, self.classes_, self.dataset.n_classes)


class EmbLRModel(BaselineModel):
    name = "emb_lr"

    def _embed(self, df: pd.DataFrame) -> np.ndarray:
        full = self.hp.get("_precomputed_full")
        if full is not None:
            return full[df.index.to_numpy()]
        M = self.dataset.embedding_matrix(df)
        if M is not None:
            return M
        raise ValueError(
            "emb_lr requires a precomputed embedding column ('embedding' or emb_*) "
            "or --emb-model (optional sentence-transformers dependency)"
        )

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "EmbLRModel":
        X = self._embed(df)
        self.pipe_ = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("clf", _make_logreg(
                float(self.hp.get("C", 1.0)),
                int(self.hp.get("max_iter", 2000)), self.seed)),
        ])
        self.pipe_.fit(X, y)
        self.classes_ = np.asarray(self.pipe_.named_steps["clf"].classes_)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        proba = self.pipe_.predict_proba(self._embed(df))
        return _align_proba(proba, self.classes_, self.dataset.n_classes)


MODEL_FACTORY = {
    "majority": MajorityModel,
    "num_lr": NumLRModel,
    "num_xgb": NumXGBModel,
    "tfidf_lr": TfidfLrModel,
    "tfidf_xgb": TfidfXgbModel,
    "strong": TfidfXgbModel,
    "emb_lr": EmbLRModel,
}


def resolve_model_name(name: str) -> str:
    key = str(name).strip().lower()
    key = MODEL_ALIASES.get(key, key)
    if key not in MODEL_FACTORY:
        raise ValueError(f"unknown model {name!r}; choose from {list(ALL_MODELS)}")
    return key


def available_models(dataset: Dataset, emb_model: str | None = None) -> list[str]:
    out = ["majority"]
    if dataset.num_cols:
        out += ["num_lr", "num_xgb"]
    if dataset.text_cols:
        out += ["tfidf_lr", "tfidf_xgb", "strong"]
    if dataset.embedding_matrix() is not None or emb_model:
        out.append("emb_lr")
    return out


def _encode_with_sentence_transformers(dataset: Dataset, model_name: str) -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "emb_lr with --emb-model requires the optional 'sentence-transformers' "
            "package (e.g. `uv add sentence-transformers`); alternatively provide a "
            "precomputed 'embedding' / emb_* column"
        ) from exc
    if not dataset.text_cols:
        raise ValueError("--emb-model requires text columns")
    model = SentenceTransformer(model_name)
    texts = list(dataset.text_series())
    return np.asarray(model.encode(texts, show_progress_bar=False, convert_to_numpy=True),
                      dtype=np.float64)


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
def _sortable_time(values) -> np.ndarray:
    s = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("int64").to_numpy(dtype=np.float64)
    if pd.api.types.is_numeric_dtype(s):
        return s.to_numpy(dtype=np.float64)
    dt = pd.to_datetime(s, errors="raise")
    return dt.astype("int64").to_numpy(dtype=np.float64)


def make_folds(
    y,
    strategy: str = "stratified",
    n_splits: int = 5,
    seed: int = SEED,
    groups=None,
    time=None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic CV folds: stratified random / entity-group / time-ordered."""
    y = np.asarray(y)
    n = y.size
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if strategy == "stratified":
        counts = np.unique(y, return_counts=True)[1]
        if counts.min() < n_splits:
            raise ValueError(
                f"stratified {n_splits}-fold needs every class >= {n_splits} rows; "
                f"smallest class has {int(counts.min())}"
            )
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(np.asarray(tr), np.asarray(va)) for tr, va in skf.split(np.zeros(n), y)]
    if strategy == "group":
        if groups is None:
            raise ValueError("strategy='group' requires a group column")
        g = np.asarray(groups)
        if g.shape != (n,):
            raise ValueError("groups must align with y")
        if np.unique(g).size < n_splits:
            raise ValueError(f"group split needs >= {n_splits} unique groups")
        try:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                            random_state=seed)
            folds = list(splitter.split(np.zeros(n), y, g))
        except Exception:  # noqa: BLE001
            splitter = GroupKFold(n_splits=n_splits)
            folds = list(splitter.split(np.zeros(n), y, g))
        return [(np.asarray(tr), np.asarray(va)) for tr, va in folds]
    if strategy == "time":
        if time is None:
            raise ValueError("strategy='time' requires a time column")
        t = _sortable_time(time)
        if t.shape != (n,):
            raise ValueError("time must align with y")
        if np.isnan(t).any():
            raise ValueError("time contains NaN")
        order = np.argsort(t, kind="mergesort")
        tscv = TimeSeriesSplit(n_splits=n_splits)
        return [(order[np.asarray(tr)], order[np.asarray(va)])
                for tr, va in tscv.split(np.zeros(n))]
    raise ValueError(f"unknown split strategy {strategy!r}; "
                     "choose from stratified / group / time")


# --------------------------------------------------------------------------
# CV runner
# --------------------------------------------------------------------------
def _resolve_metric(metric: str | None, n_classes: int) -> str:
    if metric in (None, "auto"):
        return "roc_auc" if n_classes == 2 else "macro_f1"
    m = evaluation.normalize_metric(metric)
    if m in ("roc_auc", "average_precision") and n_classes != 2:
        raise ValueError(f"metric {m!r} is binary-only; multiclass tasks use accuracy / f1 / macro_f1")
    return m


def run_cv(
    dataset: Dataset,
    models: str | list[str] | None = None,
    *,
    split: str = "stratified",
    n_splits: int = 5,
    seed: int = SEED,
    metric: str = "auto",
    bootstrap_B: int = 2000,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    resample: str = "auto",
    reference: str | None = None,
    per_fold: bool = False,
    model_params: dict[str, dict[str, Any]] | None = None,
    emb_model: str | None = None,
) -> dict[str, Any]:
    """Run fold-local CV baselines + paired bootstrap comparisons on one dataset."""
    t0 = time.time()
    if models is None or (isinstance(models, str) and models.strip().lower() == "all"):
        model_list = available_models(dataset, emb_model=emb_model)
    elif isinstance(models, str):
        model_list = [resolve_model_name(m) for m in _as_list(models) or []]
    else:
        model_list = [resolve_model_name(m) for m in models]
    if not model_list:
        raise ValueError("no models selected")
    if len(set(model_list)) != len(model_list):
        raise ValueError("duplicate model names in selection")

    resolved_metric = _resolve_metric(metric, dataset.n_classes)
    if bootstrap_B < 2000:
        raise ValueError("bootstrap_B must be >= 2000 (pre-registered)")

    if resample == "auto":
        resample = "group" if dataset.group_col else "row"
    if resample not in ("row", "group"):
        raise ValueError("resample must be 'row' or 'group'")
    if resample == "group" and not dataset.group_col:
        raise ValueError("resample='group' requires dataset.group_col")

    if reference is not None:
        reference = resolve_model_name(reference)
        if reference not in model_list:
            raise ValueError(f"reference model {reference!r} is not in models {model_list}")
        if len(model_list) < 2:
            reference = None

    folds = make_folds(
        dataset.y, strategy=split, n_splits=n_splits, seed=seed,
        groups=(dataset.df[dataset.group_col].to_numpy() if dataset.group_col else None),
        time=(dataset.df[dataset.time_col].to_numpy() if dataset.time_col else None),
    )

    pre_emb = None
    if "emb_lr" in model_list and dataset.embedding_matrix() is None:
        if not emb_model:
            raise ValueError(
                "emb_lr requires a precomputed embedding column or emb_model"
            )
        pre_emb = _encode_with_sentence_transformers(dataset, emb_model)

    n, C = dataset.n_rows, dataset.n_classes
    classes_idx = np.arange(C)
    oof_by_model: dict[str, np.ndarray] = {}
    models_res: dict[str, Any] = {}
    used_params: dict[str, dict[str, Any]] = {}
    groups_full = dataset.df[dataset.group_col].to_numpy() if resample == "group" else None

    for mname in model_list:
        params = {**MODEL_DEFAULTS.get(mname, {}),
                  **((model_params or {}).get(mname) or {})}
        params = {k: v for k, v in params.items() if v is not None}
        if mname == "emb_lr" and pre_emb is not None:
            params["_precomputed_full"] = pre_emb
        used_params[mname] = {k: v for k, v in params.items()
                              if not k.startswith("_")}
        oof = np.full((n, C), np.nan, dtype=np.float64)
        fold_records: list[dict[str, Any]] = []
        for k, (tr_idx, va_idx) in enumerate(folds):
            y_tr = dataset.y[tr_idx]
            if np.unique(y_tr).size < 2:
                raise ValueError(
                    f"fold {k} training split has a single class; reduce n_splits "
                    "or change split/groups"
                )
            model = MODEL_FACTORY[mname](dataset, seed=seed, **params)
            model.fit(dataset.df.iloc[tr_idx], y_tr)
            proba = np.asarray(model.predict_proba(dataset.df.iloc[va_idx]),
                               dtype=np.float64)
            if proba.shape != (va_idx.size, C):
                raise ValueError(
                    f"model {mname} returned proba shape {proba.shape}, expected {(va_idx.size, C)}"
                )
            oof[va_idx] = proba
            if per_fold:
                fm = evaluation.evaluate_generic(
                    dataset.y[va_idx], proba, metric=resolved_metric,
                    classes=classes_idx,
                )
                fold_records.append({
                    "fold": k, "n": int(va_idx.size), "value": fm["value"],
                    "metrics": fm["metrics"],
                })
        eval_mask = ~np.isnan(oof[:, 0])
        oof_by_model[mname] = oof
        models_res[mname] = {"fold_records": fold_records}

    # all models share the same folds -> same evaluated mask (time split drops
    # the initial warm-up block; every other split covers all rows).
    eval_mask = ~np.isnan(oof_by_model[model_list[0]][:, 0])
    eval_idx = np.where(eval_mask)[0]
    y_eval = dataset.y[eval_mask]
    ids_eval = dataset.sample_ids[eval_mask]
    groups_eval = groups_full[eval_mask] if groups_full is not None else None
    if eval_idx.size == 0:
        raise ValueError("no rows were evaluated (empty folds?)")

    for mname in model_list:
        scores = oof_by_model[mname][eval_mask]
        point = evaluation.evaluate_generic(
            y_eval, scores, metric=resolved_metric, sample_ids=ids_eval,
            groups=groups_eval, classes=classes_idx,
        )
        ci = evaluation.single_ci_generic(
            y_eval, scores, metric=resolved_metric, sample_ids=ids_eval,
            groups=groups_eval, B=bootstrap_B, seed=bootstrap_seed,
            classes=classes_idx,
        )
        rec = {
            "point": point,
            "ci": {
                "metric": ci["metric"], "value": ci["value"],
                "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                "B": ci["B"], "n_skipped": ci["n_skipped"], "seed": ci["seed"],
            },
        }
        if per_fold:
            rec["fold_records"] = models_res[mname]["fold_records"]
        models_res[mname] = rec

    comparisons: dict[str, Any] = {}
    if reference is not None:
        ref_scores = oof_by_model[reference][eval_mask]
        for mname in model_list:
            if mname == reference:
                continue
            comp = evaluation.paired_delta_generic(
                y_eval, oof_by_model[mname][eval_mask], ref_scores,
                metric=resolved_metric, sample_ids=ids_eval, groups=groups_eval,
                B=bootstrap_B, seed=bootstrap_seed, classes=classes_idx,
            )
            comparisons[f"{mname}-{reference}"] = comp

    result: dict[str, Any] = {
        "harness": "campaign2.harness",
        "harness_version": "r1",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset.summary(),
        "config": {
            "models": model_list,
            "split": split,
            "n_splits": int(n_splits),
            "seed": int(seed),
            "metric": resolved_metric,
            "metrics_version": evaluation.METRICS_VERSION_GENERIC,
            "bootstrap_B": int(bootstrap_B),
            "bootstrap_seed": int(bootstrap_seed),
            "resample": resample,
            "reference": reference,
            "per_fold": bool(per_fold),
            "emb_model": emb_model,
            "model_params": used_params,
            "fold_sizes": [
                {"fold": k, "n_train": int(tr.size), "n_val": int(va.size)}
                for k, (tr, va) in enumerate(folds)
            ],
        },
        "n_eval": int(eval_idx.size),
        "eval_class_counts": {
            str(dataset.classes_[i]): int((y_eval == i).sum()) for i in range(C)
        },
        "models": models_res,
        "comparisons": comparisons,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }
    return result


# --------------------------------------------------------------------------
# JSON sanitisation + summary formatting + CLI
# --------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays; non-finite floats -> None."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _fmt(x: Any, nd: int = 4) -> str:
    if x is None:
        return "n/a"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return "n/a" if not np.isfinite(v) else f"{v:.{nd}f}"


def format_summary(res: dict[str, Any]) -> str:
    ds = res["dataset"]
    cfg = res["config"]
    primary_key = "f1" if cfg["metric"] in ("f1", "macro_f1") else cfg["metric"]
    lines = [
        f"dataset={ds['name']} n={ds['n_rows']} n_eval={res['n_eval']} "
        f"classes={ds['n_classes']} split={cfg['split']}({cfg['n_splits']}) "
        f"seed={cfg['seed']} resample={cfg['resample']} metric={cfg['metric']} "
        f"B={cfg['bootstrap_B']}",
        "",
        f"{'model':<12} {'primary':>9}  {'95% CI':<19} secondary",
    ]
    for m in cfg["models"]:
        mr = res["models"][m]
        pt = mr["point"]
        ci = mr["ci"]
        sec = ", ".join(
            f"{k}={_fmt(v)}" for k, v in pt["metrics"].items() if k != primary_key
        )
        lines.append(
            f"{m:<12} {_fmt(pt['value']):>9}  "
            f"[{_fmt(ci['ci_low'])}, {_fmt(ci['ci_high'])}]  {sec}"
        )
    if res["comparisons"]:
        lines.append("")
        lines.append(
            f"paired Δ vs {cfg['reference']} (percentile 95% CI; MDE80=2.8·SE_Δ):"
        )
        for name, c in res["comparisons"].items():
            lines.append(
                f"  {name:<26} Δ={_fmt(c['delta'])} "
                f"[{_fmt(c['ci_low'])}, {_fmt(c['ci_high'])}] "
                f"SE={_fmt(c['se'])} MDE80={_fmt(c['mde80'])}"
            )
    lines.append("")
    lines.append(
        f"metrics_version={cfg['metrics_version']} runtime={res['runtime_seconds']}s"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m experiments.campaign2.harness",
        description="Phase 2 generic baseline harness (fold-local CV + paired bootstrap).",
    )
    p.add_argument("--dataset", required=True,
                   help="builtin name (toy_digits / toy_synthetic / toy_sms_spam), "
                        "local csv/parquet/jsonl path, or registry name")
    p.add_argument("--model", default="all",
                   help="comma-separated baseline names or 'all' "
                        "(majority,num_lr,num_xgb,tfidf_lr,tfidf_xgb,strong,emb_lr)")
    p.add_argument("--split", choices=["stratified", "group", "time"], default="stratified")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--metric", default="auto",
                   help="roc_auc | average_precision | accuracy | f1 | macro_f1 | auto")
    p.add_argument("--bootstrap", type=int, default=2000,
                   help="bootstrap resamples (>= 2000)")
    p.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    p.add_argument("--resample", choices=["auto", "row", "group"], default="auto")
    p.add_argument("--reference", default=None,
                   help="reference model for paired Δ (default: strong > majority > first; "
                        "use 'none' to skip comparisons)")
    p.add_argument("--label-col", default="label")
    p.add_argument("--text-cols", default=None)
    p.add_argument("--num-cols", default=None)
    p.add_argument("--group-col", default=None)
    p.add_argument("--time-col", default=None)
    p.add_argument("--id-col", default=None)
    p.add_argument("--emb-model", default=None,
                   help="sentence-transformers model name for emb_lr (optional dependency)")
    p.add_argument("--char", action="store_true",
                   help="enable char n-gram TF-IDF for tfidf_lr / tfidf_xgb")
    p.add_argument("--C", dest="C", type=float, default=None,
                   help="inverse regularization for LR models")
    p.add_argument("--min-df", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="use only the first N rows")
    p.add_argument("--per-fold", action="store_true")
    p.add_argument("--out", default=None, help="write full JSON result to this path")
    p.add_argument("--json", action="store_true", help="print JSON instead of the table")
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    dataset = load_dataset(
        args.dataset,
        label_col=args.label_col,
        text_cols=args.text_cols,
        num_cols=args.num_cols,
        group_col=args.group_col,
        time_col=args.time_col,
        id_col=args.id_col,
        limit=args.limit,
    )
    if args.model.strip().lower() == "all":
        models = available_models(dataset, emb_model=args.emb_model)
    else:
        models = _as_list(args.model) or []

    if args.reference is None:
        if len(models) < 2:
            reference = None
        elif "strong" in models:
            reference = "strong"
        elif "majority" in models:
            reference = "majority"
        else:
            reference = models[0]
    elif args.reference.strip().lower() in ("none", ""):
        reference = None
    else:
        reference = args.reference

    model_params: dict[str, dict[str, Any]] = {}
    for m in models:
        params: dict[str, Any] = {}
        if m in ("tfidf_lr", "tfidf_xgb", "strong"):
            if args.min_df is not None:
                params["min_df"] = args.min_df
            if args.char and m != "strong":
                params["char"] = True
        if m in ("num_lr", "tfidf_lr", "emb_lr") and args.C is not None:
            params["C"] = args.C
        if params:
            model_params[m] = params

    res = run_cv(
        dataset, models, split=args.split, n_splits=args.n_splits, seed=args.seed,
        metric=args.metric, bootstrap_B=args.bootstrap,
        bootstrap_seed=args.bootstrap_seed, resample=args.resample,
        reference=reference, per_fold=args.per_fold,
        model_params=model_params, emb_model=args.emb_model,
    )
    payload = to_jsonable(res)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_summary(payload))
        if args.out:
            print(f"wrote {args.out}")
    return payload


if __name__ == "__main__":
    main()
