"""Frozen evaluation layer (W1) — implements docs/metrics.md v1.

Single source of truth for metrics and paired-bootstrap CIs. W3/W4 MUST
reuse this module (docs/metrics.md §8); do not re-implement metrics elsewhere.

Conventions (pre-registered):
- ROC-AUC: sklearn ``roc_auc_score`` (Mann-Whitney with tie correction).
- AP / "PR-AUC": sklearn ``average_precision_score`` — step-wise, no interpolation.
- Top-K: sort by (-score, sample_id); K = ceil(frac * n); fixed K=100 capped at n.
- KS: max|TPR - FPR| over sklearn ``roc_curve`` thresholds.
- Paired bootstrap: resample users (sample_id) with replacement, shared indices
  across metrics/models, percentile 95% CI, seed 20261220, B >= 2000.
- Degenerate (single-class) resamples are skipped and counted.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from agentxgb import BOOTSTRAP_SEED

METRICS_VERSION = "v1"

METRICS = (
    "roc_auc",
    "average_precision",
    "recall_at_1pct",
    "recall_at_2pct",
    "recall_at_5pct",
    "recall_at_100",
    "precision_at_1pct",
    "precision_at_2pct",
    "precision_at_5pct",
    "ks",
)

K_FRACS = {"1pct": 0.01, "2pct": 0.02, "5pct": 0.05}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _as_arrays(y_true, y_score, sample_ids=None):
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape:
        raise ValueError("y_true and y_score must be 1-D of equal length")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be binary 0/1")
    if not np.isfinite(s).all():
        raise ValueError("y_score must be finite")
    n = y.size
    ids = np.arange(n) if sample_ids is None else np.asarray(sample_ids)
    if ids.shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    return y, s, ids


def _prepare_groups(y: np.ndarray, groups) -> dict | None:
    """Validate cluster ids; return precomputed unique groups + row indices.

    ``groups=None`` -> None (row-level v1 behaviour, byte-identical).
    ``groups`` given (pooled multi-window rows) -> resample unique groups
    with replacement and expand to all rows of the sampled groups.
    """
    if groups is None:
        return None
    g = np.asarray(groups)
    if g.shape != y.shape:
        raise ValueError("groups must align with y_true")
    uniq = np.unique(g)
    row_idx = [np.where(g == u)[0] for u in uniq]
    n_pos_groups = int(sum(1 for idx in row_idx if int(y[idx].sum()) > 0))
    return {"uniq": uniq, "row_idx": row_idx,
            "n_groups": int(len(uniq)), "n_pos_groups": n_pos_groups}


def _draw_indices(rng, n: int, gstat: dict | None) -> np.ndarray:
    """One bootstrap draw: row-level (gstat None) or user-cluster."""
    if gstat is None:
        return rng.integers(0, n, size=n)
    draws = rng.integers(0, gstat["n_groups"], size=gstat["n_groups"])
    return np.concatenate([gstat["row_idx"][j] for j in draws])


def top_k_indices(scores: np.ndarray, ids: np.ndarray, k: int) -> np.ndarray:
    """Indices of the top-k scores; ties broken by sample_id ascending."""
    k = max(1, min(int(k), scores.size))
    order = np.lexsort((ids, -scores))
    return order[:k]


def _metric_values(y: np.ndarray, s: np.ndarray, ids: np.ndarray) -> dict[str, float]:
    """All METRICS for one (sub)sample. NaN where undefined."""
    n = y.size
    n_pos = int(y.sum())
    out: dict[str, float] = {}

    if n_pos == 0 or n_pos == n:
        out["roc_auc"] = float("nan")
        out["average_precision"] = float("nan")
        out["ks"] = float("nan")
    else:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["average_precision"] = float(average_precision_score(y, s))
        fpr, tpr, _ = roc_curve(y, s)
        out["ks"] = float(np.max(tpr - fpr))

    for name, frac in K_FRACS.items():
        k = math.ceil(frac * n)
        idx = top_k_indices(s, ids, k)
        tp = int(y[idx].sum())
        out[f"recall_at_{name}"] = tp / n_pos if n_pos > 0 else float("nan")
        out[f"precision_at_{name}"] = tp / idx.size

    idx = top_k_indices(s, ids, min(100, n))
    tp = int(y[idx].sum())
    out["recall_at_100"] = tp / n_pos if n_pos > 0 else float("nan")
    return out


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def evaluate(y_true, y_score, sample_ids=None, groups=None) -> dict:
    """Point metrics + sample composition (aggregate only).

    ``groups`` given (pooled rows, e.g. user id) adds n_groups/n_pos_groups
    cluster fields (PROTOCOL_V2 §8.2); ``groups=None`` is v1 byte-identical.
    """
    y, s, ids = _as_arrays(y_true, y_score, sample_ids)
    gstat = _prepare_groups(y, groups)
    out = _metric_values(y, s, ids)
    n = y.size
    n_pos = int(y.sum())
    out.update(
        n=n,
        n_pos=n_pos,
        n_neg=n - n_pos,
        pos_rate=n_pos / n if n else float("nan"),
        metrics_version=METRICS_VERSION,
    )
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        out["n_pos_groups"] = gstat["n_pos_groups"]
    return out


def paired_delta(
    y_true,
    score_a,
    score_b,
    sample_ids=None,
    B: int = 2000,
    seed: int = BOOTSTRAP_SEED,
    groups=None,
) -> dict:
    """Paired bootstrap for Δ = M(a) − M(b), all METRICS, shared resamples.

    Resampling unit = row = sample_id (v1); when ``groups`` is given (pooled
    multi-window rows), resample unique groups with replacement and expand to
    all rows of sampled groups (user-cluster bootstrap, PROTOCOL_V2 §4.2/§8.2).
    ``groups=None`` is byte-identical to v1.
    """
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    y, sa, ids = _as_arrays(y_true, score_a, sample_ids)
    _, sb, _ = _as_arrays(y_true, score_b, sample_ids)
    gstat = _prepare_groups(y, groups)
    n = y.size

    point_a = _metric_values(y, sa, ids)
    point_b = _metric_values(y, sb, ids)

    rng = np.random.default_rng(seed)
    deltas = np.full((B, len(METRICS)), np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, n, gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skipped += 1
            continue
        ma = _metric_values(yb, sa[idx], ids[idx])
        mb = _metric_values(yb, sb[idx], ids[idx])
        deltas[b] = [ma[m] - mb[m] for m in METRICS]

    if n_skipped / B > 0.01:
        warnings.warn(f"{n_skipped}/{B} bootstrap resamples skipped (single-class)")

    res = {
        "delta": {}, "ci_low": {}, "ci_high": {}, "se": {}, "mde80": {}, "p_two_sided": {},
        "B": B, "n_skipped": n_skipped, "seed": seed, "n": n,
        "n_pos": int(y.sum()), "metrics_version": METRICS_VERSION,
    }
    if gstat is not None:
        res["n_groups"] = gstat["n_groups"]
        res["n_pos_groups"] = gstat["n_pos_groups"]
    for j, m in enumerate(METRICS):
        d = deltas[:, j]
        d = d[np.isfinite(d)]
        res["delta"][m] = point_a[m] - point_b[m]
        if d.size == 0:
            res["ci_low"][m] = res["ci_high"][m] = res["se"][m] = float("nan")
            res["mde80"][m] = res["p_two_sided"][m] = float("nan")
            continue
        lo, hi = np.quantile(d, [0.025, 0.975])
        se = float(np.std(d, ddof=1))
        res["ci_low"][m] = float(lo)
        res["ci_high"][m] = float(hi)
        res["se"][m] = se
        res["mde80"][m] = 2.8 * se
        p = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
        res["p_two_sided"][m] = min(1.0, p)
    return res


def single_ci(y_true, y_score, sample_ids=None, B: int = 2000, seed: int = BOOTSTRAP_SEED,
              groups=None) -> dict:
    """Non-paired percentile CI for one model's metrics (reporting aid).

    ``groups`` given -> user-cluster bootstrap (PROTOCOL_V2 §4.2/§8.2);
    ``groups=None`` is byte-identical to v1.
    """
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    y, s, ids = _as_arrays(y_true, y_score, sample_ids)
    gstat = _prepare_groups(y, groups)
    n = y.size
    point = _metric_values(y, s, ids)
    rng = np.random.default_rng(seed)
    vals = np.full((B, len(METRICS)), np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, n, gstat)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            n_skipped += 1
            continue
        vals[b] = [_metric_values(yb, s[idx], ids[idx])[m] for m in METRICS]
    res = {"point": point, "ci_low": {}, "ci_high": {}, "B": B, "n_skipped": n_skipped,
           "seed": seed, "metrics_version": METRICS_VERSION}
    if gstat is not None:
        res["n_groups"] = gstat["n_groups"]
        res["n_pos_groups"] = gstat["n_pos_groups"]
    for j, m in enumerate(METRICS):
        v = vals[:, j]
        v = v[np.isfinite(v)]
        if v.size:
            lo, hi = np.quantile(v, [0.025, 0.975])
            res["ci_low"][m], res["ci_high"][m] = float(lo), float(hi)
        else:
            res["ci_low"][m] = res["ci_high"][m] = float("nan")
    return res