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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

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

# ==========================================================================
# Generic task evaluator (Phase 2 extension, metrics_version = "v2")
# --------------------------------------------------------------------------
# The v1 functions above are frozen and byte-identical (binary, fixed METRICS
# tuple). Phase 2 adds multi-class / accuracy / F1 support and a configurable
# primary metric without touching v1:
#   * evaluate_generic / single_ci_generic / paired_delta_generic
#   * same bootstrap conventions: resample rows (or unique groups when
#     ``groups`` is passed), shared resamples for paired deltas, percentile
#     95% CI, seed 20261220, B >= 2000, MDE80 = 2.8 * SE_delta, p_two_sided.
#   * outputs carry ``metrics_version: "v2"`` -- NOT comparable across
#     versions with v1-tagged numbers (v1 numbers stay v1; use the v1 API for
#     binary runs that must match docs/metrics.md v1 exactly).
#
# Supported primary metrics (``metric=``):
#   binary (2 declared classes): roc_auc, average_precision, accuracy, f1
#   multiclass (C classes):      accuracy, f1 / macro_f1 (macro-F1)
# Scores: 1-D probability of class index 1 for binary, or a 2-D (n, C)
# probability matrix whose columns follow ``classes`` (sorted). 1-D binary
# scores use the 0.5 threshold for accuracy/F1; 2-D matrices use argmax.
# Degenerate (single-class) binary bootstrap draws are skipped and counted,
# exactly like v1; multiclass draws are always scored over the fixed class
# set (zero_division=0; missing class contributes 0 to macro-F1).
# ==========================================================================

METRICS_VERSION_GENERIC = "v2"
GENERIC_METRICS = ("roc_auc", "average_precision", "accuracy", "f1")
_METRIC_ALIASES = {"macro_f1": "macro_f1", "f1_macro": "macro_f1"}


def _normalize_metric(metric: str) -> str:
    m = str(metric).strip().lower()
    if m in _METRIC_ALIASES:
        return _METRIC_ALIASES[m]
    if m not in GENERIC_METRICS:
        raise ValueError(
            f"unknown metric {metric!r}; supported: {(*GENERIC_METRICS, 'macro_f1')}")
    return m


def _as_generic_classes(y: np.ndarray, classes) -> np.ndarray:
    if classes is None:
        top = int(y.max()) if y.size else 0
        classes_arr = np.arange(max(top + 1, 2))
    else:
        classes_arr = np.asarray(classes)
        if classes_arr.ndim != 1 or classes_arr.size < 2:
            raise ValueError("classes must be a 1-D array with >= 2 values")
        if np.unique(classes_arr).size != classes_arr.size:
            raise ValueError("classes must be unique")
        classes_arr = np.sort(classes_arr)
    return classes_arr


def _as_generic_inputs(y_true, y_score, sample_ids, classes):
    y_raw = np.asarray(y_true)
    if y_raw.ndim != 1:
        raise ValueError("y_true must be 1-D")
    if y_raw.size == 0:
        raise ValueError("y_true must be non-empty")
    if y_raw.dtype.kind not in "biuf":
        raise ValueError("y_true must be integer-encoded class labels")
    y_raw = y_raw.astype(np.int64)
    cls = _as_generic_classes(y_raw, classes)
    pos = np.searchsorted(cls, y_raw)
    if np.any(pos >= cls.size) or np.any(cls[np.minimum(pos, cls.size - 1)] != y_raw):
        raise ValueError("y_true contains labels not present in classes")
    y = pos.astype(np.int64)
    C = cls.size

    s = np.asarray(y_score, dtype=np.float64)
    if s.ndim == 1:
        if s.shape[0] != y.shape[0]:
            raise ValueError("y_true and y_score must have equal length")
        if C != 2:
            raise ValueError("1-D scores are only valid for binary (2-class) tasks; "
                             "pass an (n, C) probability matrix for multiclass")
        if not np.isfinite(s).all():
            raise ValueError("y_score must be finite")
        s2 = np.column_stack([1.0 - s, s])
        binary_1d = True
    elif s.ndim == 2:
        if s.shape != (y.shape[0], C):
            raise ValueError(f"y_score must have shape (n, {C}), got {s.shape}")
        if not np.isfinite(s).all():
            raise ValueError("y_score must be finite")
        s2 = s
        binary_1d = False
    else:
        raise ValueError("y_score must be 1-D or 2-D")

    n = y.size
    ids = np.arange(n) if sample_ids is None else np.asarray(sample_ids)
    if ids.shape != (n,):
        raise ValueError("sample_ids must align with y_true")
    return y, s2, ids, cls, binary_1d


def _generic_predict(y: np.ndarray, s2: np.ndarray, binary_1d: bool) -> np.ndarray:
    if binary_1d:
        return (s2[:, 1] >= 0.5).astype(np.int64)
    return np.argmax(s2, axis=1).astype(np.int64)


def _generic_metric_values(y: np.ndarray, s2: np.ndarray, cls: np.ndarray,
                           binary_1d: bool) -> dict[str, float]:
    C = cls.size
    out: dict[str, float] = {}
    if C == 2:
        n_pos = int(y.sum())
        if n_pos == 0 or n_pos == y.size:
            out["roc_auc"] = float("nan")
            out["average_precision"] = float("nan")
        else:
            out["roc_auc"] = float(roc_auc_score(y, s2[:, 1]))
            out["average_precision"] = float(average_precision_score(y, s2[:, 1]))
    pred = _generic_predict(y, s2, binary_1d)
    out["accuracy"] = float(np.mean(pred == y))
    if C == 2:
        out["f1"] = float(f1_score(y, pred, labels=[0, 1], average="binary",
                                   zero_division=0))
    else:
        out["f1"] = float(f1_score(y, pred, labels=np.arange(C),
                                   average="macro", zero_division=0))
    return out


def _generic_point(y, s2, cls, binary_1d, metric):
    vals = _generic_metric_values(y, s2, cls, binary_1d)
    key = "f1" if metric in ("f1", "macro_f1") else metric
    return vals, vals[key]


def evaluate_generic(
    y_true, y_score, metric: str = "roc_auc", sample_ids=None,
    groups=None, classes=None,
) -> dict:
    """Point metrics for binary or multiclass tasks (metrics_version v2).

    Returns the primary metric under ``value`` plus every applicable metric
    under ``metrics``. Binary tasks report roc_auc / average_precision /
    accuracy / f1 (positive class); multiclass tasks report accuracy and
    macro-F1, plus per-class F1 and support.
    """
    m = _normalize_metric(metric)
    y, s2, ids, cls, binary_1d = _as_generic_inputs(y_true, y_score, sample_ids, classes)
    C = cls.size
    if m in ("roc_auc", "average_precision") and C != 2:
        raise ValueError(f"metric {m!r} is binary-only; use accuracy or macro_f1 "
                         "for multiclass tasks")
    vals, value = _generic_point(y, s2, cls, binary_1d, m)
    gstat = _prepare_groups(y, groups)
    pred = _generic_predict(y, s2, binary_1d)
    per_class_f1 = f1_score(y, pred, labels=np.arange(C), average=None, zero_division=0)
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "metric": m,
        "value": value,
        "metrics": vals,
        "n": int(y.size),
        "n_classes": int(C),
        "classes": cls.tolist(),
        "per_class_f1": {str(cls[i]): float(per_class_f1[i]) for i in range(C)},
        "support": {str(cls[i]): int((y == i).sum()) for i in range(C)},
    }
    if C == 2:
        out["n_pos"] = int(y.sum())
        out["n_neg"] = int(y.size - y.sum())
        out["pos_rate"] = float(y.sum() / y.size)
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        if C == 2:
            out["n_pos_groups"] = gstat["n_pos_groups"]
    return out


def _generic_bootstrap_values(y, s2, cls, binary_1d, metric, gstat, B, seed):
    C = cls.size
    key = "f1" if metric in ("f1", "macro_f1") else metric
    n = y.size
    rng = np.random.default_rng(seed)
    vals = np.full(B, np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, n, gstat)
        yb = y[idx]
        if C == 2 and (yb.sum() == 0 or yb.sum() == len(yb)):
            n_skipped += 1
            continue
        vals[b] = _generic_metric_values(yb, s2[idx], cls, binary_1d)[key]
    return vals, n_skipped


def single_ci_generic(
    y_true, y_score, metric: str = "roc_auc", sample_ids=None, groups=None,
    B: int = 2000, seed: int = BOOTSTRAP_SEED, classes=None,
) -> dict:
    """Non-paired percentile CI for one model's primary metric (v2)."""
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    m = _normalize_metric(metric)
    y, s2, ids, cls, binary_1d = _as_generic_inputs(y_true, y_score, sample_ids, classes)
    C = cls.size
    if m in ("roc_auc", "average_precision") and C != 2:
        raise ValueError(f"metric {m!r} is binary-only")
    point = evaluate_generic(y_true, y_score, metric=m, sample_ids=ids,
                             groups=groups, classes=cls)
    gstat = _prepare_groups(y, groups)
    vals, n_skipped = _generic_bootstrap_values(y, s2, cls, binary_1d, m, gstat, B, seed)
    v = vals[np.isfinite(vals)]
    if v.size:
        lo, hi = np.quantile(v, [0.025, 0.975])
    else:
        lo = hi = float("nan")
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "metric": m,
        "value": point["value"],
        "ci_low": float(lo),
        "ci_high": float(hi),
        "B": int(B),
        "n_skipped": int(n_skipped),
        "seed": int(seed),
        "n": int(y.size),
        "point": point,
    }
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        if C == 2:
            out["n_pos_groups"] = gstat["n_pos_groups"]
    return out


def paired_delta_generic(
    y_true, score_a, score_b, metric: str = "roc_auc", sample_ids=None,
    groups=None, B: int = 2000, seed: int = BOOTSTRAP_SEED, classes=None,
) -> dict:
    """Paired bootstrap for Δ = M(a) − M(b) on one configurable metric (v2)."""
    if B < 2000:
        raise ValueError("B must be >= 2000 (pre-registered)")
    m = _normalize_metric(metric)
    y, sa, ids, cls, binary_1d = _as_generic_inputs(y_true, score_a, sample_ids, classes)
    _, sb, _, _, _ = _as_generic_inputs(y_true, score_b, sample_ids, classes)
    C = cls.size
    if m in ("roc_auc", "average_precision") and C != 2:
        raise ValueError(f"metric {m!r} is binary-only")
    gstat = _prepare_groups(y, groups)

    _, point_a = _generic_point(y, sa, cls, binary_1d, m)
    _, point_b = _generic_point(y, sb, cls, binary_1d, m)
    key = "f1" if m in ("f1", "macro_f1") else m

    rng = np.random.default_rng(seed)
    deltas = np.full(B, np.nan)
    n_skipped = 0
    for b in range(B):
        idx = _draw_indices(rng, y.size, gstat)
        yb = y[idx]
        if C == 2 and (yb.sum() == 0 or yb.sum() == len(yb)):
            n_skipped += 1
            continue
        va = _generic_metric_values(yb, sa[idx], cls, binary_1d)[key]
        vb = _generic_metric_values(yb, sb[idx], cls, binary_1d)[key]
        deltas[b] = va - vb
    if n_skipped / B > 0.01:
        warnings.warn(f"{n_skipped}/{B} bootstrap resamples skipped (single-class)")

    d = deltas[np.isfinite(deltas)]
    out = {
        "metrics_version": METRICS_VERSION_GENERIC,
        "metric": m,
        "delta": float(point_a - point_b),
        "value_a": float(point_a),
        "value_b": float(point_b),
        "B": int(B),
        "n_skipped": int(n_skipped),
        "seed": int(seed),
        "n": int(y.size),
        "n_classes": int(C),
    }
    if gstat is not None:
        out["n_groups"] = gstat["n_groups"]
        if C == 2:
            out["n_pos_groups"] = gstat["n_pos_groups"]
    if d.size == 0:
        out.update(ci_low=float("nan"), ci_high=float("nan"), se=float("nan"),
                   mde80=float("nan"), p_two_sided=float("nan"))
        return out
    lo, hi = np.quantile(d, [0.025, 0.975])
    se = float(np.std(d, ddof=1))
    p = 2.0 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
    out.update(
        ci_low=float(lo), ci_high=float(hi), se=se, mde80=2.8 * se,
        p_two_sided=min(1.0, p),
    )
    return out


# Public alias for callers that validate a metric name before running folds.
normalize_metric = _normalize_metric
