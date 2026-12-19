"""Stage-B helpers bridging W4 validation to the W3 growth core (train-only).

Nothing in this module reads test/oot labels.  All metrics delegate to
``agentxgb.evaluation`` (frozen protocol, docs/metrics.md v1).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from agentxgb import BOOTSTRAP_SEED, SEED, baselines as B, data, evaluation
from agentxgb import features as F
from agentxgb import loop as L
from agentxgb import miner as M
from agentxgb import scoring as S
from agentxgb import taxonomy as tx
from experiments import common

W4_CACHE = common.W4_CACHE
LAM = 1.0


def log(prefix: str, msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}][{prefix}] {msg}", flush=True)


# --------------------------------------------------------------------------
# taxonomy / incidence on train only
# --------------------------------------------------------------------------
def train_hosts() -> list[str]:
    hc = common.host_user_counts_train()
    return sorted(hc["host"].unique().to_list())


def train_taxonomy(include_sensitive: bool = False) -> tx.Taxonomy:
    return tx.seed_taxonomy(restrict_to_hosts=train_hosts(), include_sensitive=include_sensitive)


def load_base(split: str = "train") -> pl.DataFrame:
    return F.as_sessionized(split)


def tag_node(hosts, tag_id: str, name: str | None = None, state: str = "active") -> tx.TagNode:
    return tx.TagNode(
        id=tag_id, name=name or tag_id, definition="machine candidate (W4 E2)",
        state=state, matchers=[tx.Matcher("host_dict", list(hosts), 1)],
    )


# --------------------------------------------------------------------------
# B3 feature builders (W3 seed taxonomy features + B0 structural)
# --------------------------------------------------------------------------
def b3_train_features(tax: tx.Taxonomy | None = None, base: pl.DataFrame | None = None,
                      ids: list[str] | None = None):
    """Return (X_main, X_tag, X_b0, units) for train (B0 + seed taxonomy features)."""
    ids = ids if ids is not None else common.train_ids()
    base = base if base is not None else load_base("train")
    tax = tax if tax is not None else train_taxonomy()
    units = tx.unit_table(base)
    X_tag = F.build_tag_features(base, tax, F.DEFAULT_TEMPLATES, F.DEFAULT_WINDOWS,
                                 sample_ids=ids, units=units)
    X_b0 = L.structural_features("train").reindex(ids)
    return X_b0.join(X_tag), X_tag, X_b0, units


def b3_variant_features(variant: str, tax: tx.Taxonomy | None = None,
                        ids: list[str] | None = None):
    """B3 features on a filtered train event frame (half / quarter / lastmonth).

    Uses W4's parity-checked B0/B1 frames (experiments/features.py) for the
    structural part and W3's tag features on the filtered event stream; the
    taxonomy is fit on train hosts only (unchanged).
    """
    ids = ids if ids is not None else common.train_ids()
    tax = tax if tax is not None else train_taxonomy()
    ev = common.events_variant(variant)
    base = F.as_sessionized(ev)
    units = tx.unit_table(base)
    X_tag = F.build_tag_features(base, tax, F.DEFAULT_TEMPLATES, F.DEFAULT_WINDOWS,
                                 sample_ids=ids, units=units)
    cached = common.load_features(variant)
    if cached is None:
        raise SystemExit(f"missing W4 feature cache variant={variant}; run exp_robustness --build-only")
    X_b0 = cached["B0"].reindex(ids)
    X_main = X_b0.join(X_tag)
    return X_main, X_tag, X_b0, base, units


# --------------------------------------------------------------------------
# result compaction
# --------------------------------------------------------------------------
DELTA_METRICS = ("roc_auc", "average_precision", "recall_at_5pct")


def compact_delta(d: dict, metrics=DELTA_METRICS) -> dict:
    out = {}
    for m in metrics:
        out[m] = {k: d[k][m] for k in ("delta", "ci_low", "ci_high", "se", "mde80", "p_two_sided")}
    out["B"] = d.get("B")
    out["seed"] = d.get("seed")
    out["n"] = d.get("n")
    out["n_pos"] = d.get("n_pos")
    out["metrics_version"] = d.get("metrics_version")
    return out


def compact_metrics(m: dict) -> dict:
    keys = ("roc_auc", "average_precision", "recall_at_1pct", "recall_at_2pct",
            "recall_at_5pct", "precision_at_5pct", "recall_at_100", "ks",
            "n", "n_pos", "n_neg", "pos_rate")
    return {k: m.get(k) for k in keys}


def paired(y, a, b, ids, B: int = common.B_DEFAULT, seed: int = BOOTSTRAP_SEED) -> dict:
    return evaluation.paired_delta(np.asarray(y), np.asarray(a, dtype=float),
                                   np.asarray(b, dtype=float), np.asarray(ids),
                                   B=B, seed=seed)


def bootstrap_single_auc(y, scores, ids, B: int = 2000, seed: int = BOOTSTRAP_SEED) -> dict:
    """Single-model metric bootstrap using the frozen evaluator (percentile CI).

    Light version of ``evaluation.single_ci`` (which redundantly recomputes all
    10 metrics 10x per resample); same resampling protocol and metric impl.
    """
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(scores, dtype=float)
    ids_arr = np.asarray(ids)
    n = y.size
    point = evaluation.evaluate(y, s, ids_arr)
    rng = np.random.default_rng(seed)
    vals = np.full(B, np.nan, dtype=float)
    for i in range(B):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        vals[i] = evaluation.evaluate(yb, s[idx], ids_arr[idx])["roc_auc"]
    v = vals[np.isfinite(vals)]
    lo, hi = np.quantile(v, [0.025, 0.975])
    return {
        "point": point,
        "ci_low": float(lo), "ci_high": float(hi),
        "se": float(np.std(v, ddof=1)) if v.size > 1 else float("nan"),
        "B": int(B), "seed": int(seed), "n_skipped": int(np.isnan(vals).sum()),
        "metrics_version": evaluation.METRICS_VERSION,
    }


# --------------------------------------------------------------------------
# generic E2 candidate feature-group builder
# --------------------------------------------------------------------------
def tag_feature_columns(tag_id: str, templates=F.DEFAULT_TEMPLATES,
                        windows=F.DEFAULT_WINDOWS) -> list[str]:
    return [F.feature_name(tag_id, t, w) for w in windows for t in templates]


def residual_gain(hits, g, h, lam: float = LAM) -> dict:
    return S.residual_gain_for_hits(np.asarray(hits, dtype=bool), g, h, lam=lam, gamma=0.0)
