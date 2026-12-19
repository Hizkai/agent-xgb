"""Shared helpers for W4 experiments (train-only, frozen protocol).

No label of test/oot is ever touched here: every helper operates on the train
split (events + train flag) or on explicitly provided arrays.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, data, evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTS_DIR = PROJECT_ROOT / "reports"
W4_CACHE = PROJECT_ROOT / ".cache" / "w4"

# frozen values from docs/metrics.md v1
VOCAB_TOP_N = B.VOCAB_TOP_N
XGB_PARAMS = B.XGB_PARAMS
B_DEFAULT = 2000
BOOT_SEED = BOOTSTRAP_SEED


def train_ids() -> list[str]:
    """Sorted train sample_ids (matches baseline feature index order)."""
    return sorted(data.load_split("train").select("sample_id").to_pandas()["sample_id"].tolist())


def load_train_labels() -> tuple[list[str], np.ndarray]:
    lab = data.load_labels("train").sort("sample_id")
    return lab["sample_id"].to_list(), lab["flag"].to_numpy()


def make_folds(y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Frozen select folds: StratifiedKFold(2, shuffle, seed=42)."""
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), y))


def train_vocab() -> list[str]:
    """Top-200 host vocab fit on train events only (same as baseline)."""
    return data.host_vocab("train", VOCAB_TOP_N)


def _feat_cache_path(variant: str, model: str) -> Path:
    return W4_CACHE / f"feat_{variant}_{model}.parquet"


def save_features(variant: str, feats: dict[str, pd.DataFrame]) -> None:
    W4_CACHE.mkdir(parents=True, exist_ok=True)
    for model, df in feats.items():
        out = df.reset_index()
        out.to_parquet(_feat_cache_path(variant, model), index=False)


def load_features(variant: str) -> dict[str, pd.DataFrame] | None:
    out = {}
    for model in ("B0", "B1", "B2b"):
        p = _feat_cache_path(variant, model)
        if not p.exists():
            return None
        df = pd.read_parquet(p).set_index("sample_id")
        df.index.name = "sample_id"
        out[model] = df.astype(np.float64)
    return out


def host_user_counts_train() -> pl.DataFrame:
    """Cached per-(sample_id, host) event counts on train (events only, no labels)."""
    W4_CACHE.mkdir(parents=True, exist_ok=True)
    p = W4_CACHE / "host_user_counts_train.parquet"
    if p.exists():
        return pl.read_parquet(p)
    hc = data.host_user_counts("train")
    hc.write_parquet(p)
    return hc


def oof_predict(X: pd.DataFrame, y: np.ndarray, folds, model_seed: int = SEED) -> np.ndarray:
    """2-fold OOF predictions with the frozen XGB hyperparameters."""
    params = {**XGB_PARAMS, "random_state": model_seed}
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in folds:
        m = xgb.XGBClassifier(**params)
        m.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def fit_predict(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame,
                model_seed: int = SEED) -> np.ndarray:
    m = xgb.XGBClassifier(**{**XGB_PARAMS, "random_state": model_seed})
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_te)[:, 1]


def paired(y: np.ndarray, a: np.ndarray, b: np.ndarray, ids, B: int = B_DEFAULT,
           seed: int = BOOT_SEED) -> dict:
    """Thin wrapper around the frozen evaluator (kept for uniform result shape)."""
    return evaluation.paired_delta(y, a, b, ids, B=B, seed=seed)


def fold_deltas(y: np.ndarray, a: np.ndarray, b: np.ndarray, ids, folds) -> dict:
    """Per-fold metric deltas (AUC / AP / Recall@5%) for G2 direction check."""
    out = {}
    ids_arr = np.asarray(ids)
    for k, (_, va) in enumerate(folds):
        ma = evaluation.evaluate(y[va], a[va], ids_arr[va])
        mb = evaluation.evaluate(y[va], b[va], ids_arr[va])
        out[f"fold{k}"] = {m: ma[m] - mb[m] for m in
                           ("roc_auc", "average_precision", "recall_at_5pct")}
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def events_variant(variant: str) -> pl.LazyFrame:
    """Train events filtered to a time-window variant (train-only, no labels).

    - full       : all 2010-01-02 .. 2010-08-31 events (28.8M)
    - half       : events in the first 50% of the train time span
    - quarter    : events in the first 25% of the train time span
    - lastmonth  : events in the last 30 days of the train window (drift probe)
    """
    lf = data.scan_events("train")
    if variant == "full":
        return lf
    meta = data.cache_meta("train")
    tmin = datetime.fromisoformat(meta["ts_min"])
    tmax = datetime.fromisoformat(meta["ts_max"])
    span = tmax - tmin
    if variant == "half":
        cut = tmin + span * 0.5
        return lf.filter(pl.col("ts") <= cut)
    if variant == "quarter":
        cut = tmin + span * 0.25
        return lf.filter(pl.col("ts") <= cut)
    if variant == "lastmonth":
        cut = tmax - timedelta(days=30)
        return lf.filter(pl.col("ts") >= cut)
    raise ValueError(f"unknown variant {variant!r}")
